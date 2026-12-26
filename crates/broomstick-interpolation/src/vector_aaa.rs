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

use super::Error;
use super::rational::{
    AaaOptions, C64, StabilityPolicy, smallest_right_singular_vector, solve_barycentric_zero_matrix,
};

#[inline]
fn to_c64(c: Complex64) -> C64 {
    C64::new(c.re, c.im)
}

#[inline]
fn from_c64(c: C64) -> Complex64 {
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
fn extract_shared_poles_c64(nodes: &[C64], den_w: &[C64]) -> Vec<C64> {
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
fn qr_factor_and_solve_multi(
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
fn hermitian_eig_jacobi(n: usize, a_in: &[C64]) -> (Vec<f64>, Vec<C64>) {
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

/// Set-Valued / Vector AAA shared-pole barycentric rational approximant for a
/// complex $P \times Q$ matrix-valued frequency response:
/// $$R(z) = \frac{\sum_{j=1}^m \frac{\alpha_j}{z - s_j}}{\sum_{j=1}^m \frac{w_j}{z - s_j}} \in \mathbb{C}^{P \times Q},$$
/// where every matrix entry shares the same support nodes $s_j$ and scalar
/// denominator weights $w_j$ (and hence the same common pole set).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct VectorAaaApproximant {
    rows: usize,
    cols: usize,
    nodes: Vec<Complex64>,
    /// Row-major `nodes.len() × (rows * cols)` numerator weight table.
    num_weights: Vec<Complex64>,
    den_weights: Vec<Complex64>,
    max_error: f64,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for VectorAaaApproximant {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct RawVectorAaa {
            rows: usize,
            cols: usize,
            nodes: Vec<Complex64>,
            num_weights: Vec<Complex64>,
            den_weights: Vec<Complex64>,
            max_error: f64,
        }

        let raw = RawVectorAaa::deserialize(deserializer)?;
        let entries = raw
            .rows
            .checked_mul(raw.cols)
            .ok_or_else(|| serde::de::Error::custom("matrix dimensions overflow"))?;
        let expected_num = raw
            .nodes
            .len()
            .checked_mul(entries)
            .ok_or_else(|| serde::de::Error::custom("weight buffer overflow"))?;

        if raw.rows == 0 || raw.cols == 0 || raw.nodes.is_empty() {
            return Err(serde::de::Error::custom(
                "VectorAaaApproximant requires non-empty dimensions and nodes",
            ));
        }

        if raw.den_weights.len() != raw.nodes.len() || raw.num_weights.len() != expected_num {
            return Err(serde::de::Error::custom(
                "VectorAaaApproximant weight buffer length mismatch",
            ));
        }

        if !raw.max_error.is_finite()
            || raw.max_error < 0.0
            || !raw.nodes.iter().all(|c| to_c64(*c).is_finite())
            || !raw.den_weights.iter().all(|c| to_c64(*c).is_finite())
            || !raw.num_weights.iter().all(|c| to_c64(*c).is_finite())
        {
            return Err(serde::de::Error::custom(
                "VectorAaaApproximant contains non-finite values",
            ));
        }

        Ok(Self {
            rows: raw.rows,
            cols: raw.cols,
            nodes: raw.nodes,
            num_weights: raw.num_weights,
            den_weights: raw.den_weights,
            max_error: raw.max_error,
        })
    }
}

impl VectorAaaApproximant {
    /// Fit a shared-pole Vector AAA rational approximant to a $P \times Q$
    /// complex matrix sampled at frequencies `z`.
    ///
    /// `h_samples` stores all sample matrices flattened in row-major order:
    /// entry `(r, c)` at sample `k` is at `h_samples[(k * rows + r) * cols + c]`.
    ///
    /// # Errors
    ///
    /// Rejects zero dimensions, fewer than 2 samples, mismatched slice lengths,
    /// non-finite samples, or invalid [`AaaOptions`].
    pub fn fit(
        rows: usize,
        cols: usize,
        z: &[Complex64],
        h_samples: &[Complex64],
        options: AaaOptions,
    ) -> Result<Self, Error> {
        let entries = rows.checked_mul(cols).ok_or(Error::Shape)?;
        let n = z.len();

        if rows == 0 || cols == 0 || n < 2 {
            return Err(Error::Shape);
        }

        let expected = n.checked_mul(entries).ok_or(Error::Shape)?;

        if h_samples.len() != expected {
            return Err(Error::SampleCount {
                expected,
                actual: h_samples.len(),
            });
        }

        if !options.tol.is_finite()
            || options.tol < 0.0
            || !options.cleanup_tol.is_finite()
            || options.cleanup_tol < 0.0
            || options.max_degree == 0
        {
            return Err(Error::Shape);
        }

        let zc: Vec<C64> = z.iter().map(|&c| to_c64(c)).collect();
        let hc: Vec<C64> = h_samples.iter().map(|&c| to_c64(c)).collect();

        for (idx, &zi) in zc.iter().enumerate() {
            if !zi.is_finite() {
                return Err(Error::NonFiniteSample { index: idx });
            }
        }

        for (idx, &hi) in hc.iter().enumerate() {
            if !hi.is_finite() {
                return Err(Error::NonFiniteSample { index: idx });
            }
        }

        // Compute per-entry normalization scales so weak off-diagonal couplings
        // receive equal accuracy weight in the stacked block-Loewner SVD.
        let mut entry_scale = vec![0.0_f64; entries];

        for k in 0..n {
            for e in 0..entries {
                let mag = hc[k * entries + e].abs();

                if mag > entry_scale[e] {
                    entry_scale[e] = mag;
                }
            }
        }

        let global_scale = entry_scale.iter().copied().fold(0.0_f64, f64::max);

        if global_scale == 0.0 {
            return Ok(Self {
                rows,
                cols,
                nodes: vec![z[0]],
                num_weights: vec![Complex64::new(0.0, 0.0); entries],
                den_weights: vec![Complex64::new(1.0, 0.0)],
                max_error: 0.0,
            });
        }

        let inv_scale: Vec<f64> = entry_scale
            .iter()
            .map(|&s| {
                if s > 1e-12 * global_scale {
                    1.0 / s
                } else {
                    1.0 / global_scale
                }
            })
            .collect();

        let max_m = options.max_degree.min(n / 2).max(1);
        let mut is_support = vec![false; n];
        let mut support_idx: Vec<usize> = Vec::with_capacity(max_m);
        let mut nodes: Vec<C64> = Vec::with_capacity(max_m);
        let mut f_sup: Vec<C64> = Vec::with_capacity(max_m * entries);

        // Initial constant matrix approximant = entry-wise sample mean.
        let mut r_vals = vec![C64::ZERO; n * entries];

        for e in 0..entries {
            let mut mean = C64::ZERO;

            for k in 0..n {
                mean = mean.add(hc[k * entries + e]);
            }

            mean = mean.scale(1.0 / (n as f64));

            for k in 0..n {
                r_vals[k * entries + e] = mean;
            }
        }

        let mut den_w: Vec<C64> = Vec::new();
        let mut max_abs_err = f64::INFINITY;
        let mut max_rel_err = f64::INFINITY;

        for _step in 0..max_m {
            let mut best_i = None;
            let mut best_err = -1.0_f64;

            for i in 0..n {
                if is_support[i] {
                    continue;
                }

                let mut sample_err = 0.0_f64;

                for e in 0..entries {
                    let err = hc[i * entries + e].sub(r_vals[i * entries + e]).abs() * inv_scale[e];

                    if err > sample_err {
                        sample_err = err;
                    }
                }

                if sample_err > best_err {
                    best_err = sample_err;
                    best_i = Some(i);
                }
            }

            let Some(pick) = best_i else {
                break;
            };

            if nodes.iter().any(|&s| s.sub(zc[pick]).abs() == 0.0) {
                is_support[pick] = true;
                continue;
            }

            is_support[pick] = true;
            support_idx.push(pick);
            nodes.push(zc[pick]);
            f_sup.extend_from_slice(&hc[pick * entries..(pick + 1) * entries]);

            let m = nodes.len();
            let test_idx: Vec<usize> = (0..n).filter(|&i| !is_support[i]).collect();

            if test_idx.is_empty() {
                den_w = vec![C64::ONE; m];
                max_abs_err = 0.0;
                max_rel_err = 0.0;
                break;
            }

            // Stacked block-Loewner matrix of shape `(test_idx.len() * entries) × m`.
            let total_rows = test_idx.len() * entries;
            let mut loewner = vec![C64::ZERO; total_rows * m];

            for (r, &ti) in test_idx.iter().enumerate() {
                for c in 0..m {
                    let inv_dz = C64::ONE.div(zc[ti].sub(nodes[c]));

                    for e in 0..entries {
                        let row_idx = r * entries + e;
                        loewner[row_idx * m + c] = hc[ti * entries + e]
                            .sub(f_sup[c * entries + e])
                            .mul(inv_dz)
                            .scale(inv_scale[e]);
                    }
                }
            }

            den_w = smallest_right_singular_vector(total_rows, m, &loewner);

            max_abs_err = 0.0;
            max_rel_err = 0.0;

            for &ti in &test_idx {
                let mut den = C64::ZERO;
                let mut cauchy_w = vec![C64::ZERO; m];

                for c in 0..m {
                    let term = den_w[c].div(zc[ti].sub(nodes[c]));
                    cauchy_w[c] = term;
                    den = den.add(term);
                }

                let den_zero = den.abs() == 0.0;

                for e in 0..entries {
                    let val = if den_zero {
                        hc[ti * entries + e]
                    } else {
                        let mut num = C64::ZERO;

                        for c in 0..m {
                            num = num.add(cauchy_w[c].mul(f_sup[c * entries + e]));
                        }

                        num.div(den)
                    };

                    r_vals[ti * entries + e] = val;
                    let abs_e = hc[ti * entries + e].sub(val).abs();
                    let rel_e = abs_e * inv_scale[e];

                    if abs_e > max_abs_err {
                        max_abs_err = abs_e;
                    }

                    if rel_e > max_rel_err {
                        max_rel_err = rel_e;
                    }
                }
            }

            for &si in &support_idx {
                for e in 0..entries {
                    r_vals[si * entries + e] = hc[si * entries + e];
                }
            }

            if max_rel_err <= options.tol {
                break;
            }
        }

        let mut num_w = vec![C64::ZERO; nodes.len() * entries];

        for c in 0..nodes.len() {
            for e in 0..entries {
                num_w[c * entries + e] = den_w[c].mul(f_sup[c * entries + e]);
            }
        }

        // Rollback-safeguarded shared-pole Froissart-doublet cleanup.
        if options.cleanup_tol > 0.0 && nodes.len() >= 2 {
            let res_thresh = options.cleanup_tol * global_scale;

            for _pass in 0..options.max_cleanup_passes {
                if nodes.len() < 2 {
                    break;
                }

                let poles = extract_shared_poles_c64(&nodes, &den_w);
                let mut bad_support: Vec<usize> = Vec::new();

                for p in &poles {
                    let mut d_prime = C64::ZERO;
                    let mut hit = false;

                    for (&s, &b) in nodes.iter().zip(den_w.iter()) {
                        let diff = p.sub(s);

                        if diff.abs() == 0.0 {
                            hit = true;
                            break;
                        }

                        let inv = C64::ONE.div(diff);
                        d_prime = d_prime.sub(b.mul(inv).mul(inv));
                    }

                    if hit || d_prime.abs() == 0.0 {
                        continue;
                    }

                    let mut res_frob_sq = 0.0_f64;

                    for e in 0..entries {
                        let mut num = C64::ZERO;

                        for c in 0..nodes.len() {
                            num = num.add(num_w[c * entries + e].div(p.sub(nodes[c])));
                        }

                        res_frob_sq += num.div(d_prime).abs_sq();
                    }

                    if res_frob_sq.sqrt() < res_thresh {
                        let mut nearest = 0_usize;
                        let mut best_d = f64::INFINITY;

                        for (j, &sj) in nodes.iter().enumerate() {
                            let d = p.sub(sj).abs();

                            if d < best_d {
                                best_d = d;
                                nearest = j;
                            }
                        }

                        if !bad_support.contains(&nearest) {
                            bad_support.push(nearest);
                        }
                    }
                }

                if bad_support.is_empty() || bad_support.len() >= nodes.len() {
                    break;
                }

                let mut cand_is_support = is_support.clone();
                let mut cand_support_idx = support_idx.clone();
                let mut cand_nodes = nodes.clone();
                let mut cand_f_sup = f_sup.clone();

                bad_support.sort_unstable_by(|a, b| b.cmp(a));

                for idx in bad_support {
                    let orig = cand_support_idx.remove(idx);
                    cand_is_support[orig] = false;
                    cand_nodes.remove(idx);
                    cand_f_sup.drain(idx * entries..(idx + 1) * entries);
                }

                let m = cand_nodes.len();
                let test_idx: Vec<usize> = (0..n).filter(|&i| !cand_is_support[i]).collect();

                if test_idx.is_empty() || m == 0 {
                    break;
                }

                let total_rows = test_idx.len() * entries;
                let mut loewner = vec![C64::ZERO; total_rows * m];

                for (r, &ti) in test_idx.iter().enumerate() {
                    for c in 0..m {
                        let inv_dz = C64::ONE.div(zc[ti].sub(cand_nodes[c]));

                        for e in 0..entries {
                            let row_idx = r * entries + e;
                            loewner[row_idx * m + c] = hc[ti * entries + e]
                                .sub(cand_f_sup[c * entries + e])
                                .mul(inv_dz)
                                .scale(inv_scale[e]);
                        }
                    }
                }

                let cand_den = smallest_right_singular_vector(total_rows, m, &loewner);
                let mut cand_num = vec![C64::ZERO; m * entries];

                for c in 0..m {
                    for e in 0..entries {
                        cand_num[c * entries + e] = cand_den[c].mul(cand_f_sup[c * entries + e]);
                    }
                }

                let mut cand_rel = 0.0_f64;
                let mut cand_abs = 0.0_f64;

                'check_err: for i in 0..n {
                    if cand_nodes.iter().any(|&node| zc[i].sub(node).abs() == 0.0) {
                        continue;
                    }

                    let mut den = C64::ZERO;
                    let mut invs = vec![C64::ZERO; m];

                    for c in 0..m {
                        let inv = C64::ONE.div(zc[i].sub(cand_nodes[c]));
                        invs[c] = inv;
                        den = den.add(cand_den[c].mul(inv));
                    }

                    if den.abs() == 0.0 {
                        cand_rel = f64::INFINITY;
                        break;
                    }

                    for e in 0..entries {
                        let mut num = C64::ZERO;

                        for c in 0..m {
                            num = num.add(cand_num[c * entries + e].mul(invs[c]));
                        }

                        let val = num.div(den);
                        let abs_e = hc[i * entries + e].sub(val).abs();

                        if !abs_e.is_finite() {
                            cand_rel = f64::INFINITY;
                            break 'check_err;
                        }

                        cand_abs = cand_abs.max(abs_e);
                        cand_rel = cand_rel.max(abs_e * inv_scale[e]);
                    }
                }

                if cand_rel <= (10.0 * max_rel_err).max(10.0 * options.tol) {
                    is_support = cand_is_support;
                    support_idx = cand_support_idx;
                    nodes = cand_nodes;
                    f_sup = cand_f_sup;
                    den_w = cand_den;
                    num_w = cand_num;
                    max_abs_err = cand_abs;
                    max_rel_err = cand_rel;
                } else {
                    break;
                }
            }
        }

        Ok(Self {
            rows,
            cols,
            nodes: nodes.into_iter().map(from_c64).collect(),
            num_weights: num_w.into_iter().map(from_c64).collect(),
            den_weights: den_w.into_iter().map(from_c64).collect(),
            max_error: max_abs_err,
        })
    }

    /// Number of matrix rows $P$.
    #[inline]
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Number of matrix columns $Q$.
    #[inline]
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Number of shared barycentric support points $m$.
    #[inline]
    #[must_use]
    pub fn support_count(&self) -> usize {
        self.nodes.len()
    }

    /// Shared rational degree $m - 1$.
    #[inline]
    #[must_use]
    pub fn degree(&self) -> usize {
        self.nodes.len().saturating_sub(1)
    }

    /// Shared support nodes $s_1, \dots, s_m$.
    #[inline]
    #[must_use]
    pub fn support_nodes(&self) -> &[Complex64] {
        &self.nodes
    }

    /// Shared scalar denominator weights $w_1, \dots, w_m$.
    #[inline]
    #[must_use]
    pub fn weights(&self) -> &[Complex64] {
        &self.den_weights
    }

    /// Maximum entry-wise sample error achieved during fitting.
    #[inline]
    #[must_use]
    pub const fn max_error(&self) -> f64 {
        self.max_error
    }

    /// Evaluate the $P \times Q$ matrix approximant at `z` into row-major buffer `out`
    /// (`out.len() == rows * cols`) with zero heap allocation.
    ///
    /// # Errors
    ///
    /// Rejects buffer length mismatch, non-finite inputs, or pole hits.
    pub fn eval_into(&self, z: Complex64, out: &mut [Complex64]) -> Result<(), Error> {
        let entries = self.rows * self.cols;

        if out.len() != entries {
            return Err(Error::SampleCount {
                expected: entries,
                actual: out.len(),
            });
        }

        let zc = to_c64(z);

        if !zc.is_finite() {
            return Err(Error::NonFinite);
        }

        let m = self.nodes.len();

        for k in 0..m {
            let sk = to_c64(self.nodes[k]);

            if zc.sub(sk).abs() == 0.0 {
                let bk = to_c64(self.den_weights[k]);

                if bk.abs() == 0.0 {
                    return Err(Error::NonFinite);
                }

                for (e, slot) in out.iter_mut().enumerate() {
                    let v = to_c64(self.num_weights[k * entries + e]).div(bk);

                    if !v.is_finite() {
                        return Err(Error::NonFinite);
                    }

                    *slot = from_c64(v);
                }

                return Ok(());
            }
        }

        let mut den = C64::ZERO;

        for j in 0..m {
            let inv = C64::ONE.div(zc.sub(to_c64(self.nodes[j])));
            den = den.add(to_c64(self.den_weights[j]).mul(inv));
        }

        if !den.is_finite() || den.abs() == 0.0 {
            return Err(Error::NonFinite);
        }

        for (e, slot) in out.iter_mut().enumerate() {
            let mut num = C64::ZERO;

            for j in 0..m {
                let inv = C64::ONE.div(zc.sub(to_c64(self.nodes[j])));
                num = num.add(to_c64(self.num_weights[j * entries + e]).mul(inv));
            }

            let v = num.div(den);

            if !v.is_finite() {
                return Err(Error::NonFinite);
            }

            *slot = from_c64(v);
        }

        Ok(())
    }

    /// Evaluate the $P \times Q$ matrix approximant at `z`, returning a row-major `Vec`.
    ///
    /// # Errors
    ///
    /// Rejects non-finite inputs or pole hits.
    pub fn eval(&self, z: Complex64) -> Result<Vec<Complex64>, Error> {
        let mut out = vec![Complex64::new(0.0, 0.0); self.rows * self.cols];
        self.eval_into(z, &mut out)?;
        Ok(out)
    }

    /// Extract the shared finite poles common to every entry of the matrix approximant.
    #[must_use]
    pub fn poles(&self) -> Vec<Complex64> {
        let nodes: Vec<C64> = self.nodes.iter().map(|&c| to_c64(c)).collect();
        let den_w: Vec<C64> = self.den_weights.iter().map(|&c| to_c64(c)).collect();

        extract_shared_poles_c64(&nodes, &den_w)
            .into_iter()
            .map(from_c64)
            .collect()
    }

    /// Build a strictly LHP-stable [`MatrixPoleResidueModel`] by applying `policy`
    /// to the shared poles and refitting all $P \times Q$ matrix residues $R_k$ and
    /// feedthrough $D$ simultaneously via a single shared Cauchy QR factorization.
    ///
    /// # Errors
    ///
    /// Rejects invalid sample counts, non-finite samples, or ill-conditioned Cauchy
    /// refit matrices.
    pub fn to_matrix_pole_residue_model(
        &self,
        sample_z: &[Complex64],
        sample_h: &[Complex64],
        policy: StabilityPolicy,
    ) -> Result<MatrixPoleResidueModel, Error> {
        let entries = self.rows * self.cols;
        let m = sample_z.len();

        if m == 0 || sample_h.len() != m * entries {
            return Err(Error::SampleCount {
                expected: m.max(1) * entries,
                actual: sample_h.len(),
            });
        }

        let raw_poles = self.poles();
        let mut poles: Vec<C64> = Vec::with_capacity(raw_poles.len());

        for p_raw in raw_poles {
            let p = match policy {
                StabilityPolicy::DiscardUnstable => {
                    if p_raw.re < 0.0 {
                        to_c64(p_raw)
                    } else {
                        continue;
                    }
                }
                StabilityPolicy::MirrorToLhp => {
                    if p_raw.re < 0.0 {
                        to_c64(p_raw)
                    } else if p_raw.re > 0.0 {
                        C64::new(-p_raw.re, p_raw.im)
                    } else {
                        continue;
                    }
                }
            };

            if !poles
                .iter()
                .any(|&q| q.sub(p).abs() <= 1e-10 * p.abs().max(1.0))
            {
                poles.push(p);
            }
        }

        let k = poles.len();
        let cols_a = k + 1;

        if m < cols_a {
            return Err(Error::SampleCount {
                expected: cols_a,
                actual: m,
            });
        }

        let mut a = vec![C64::ZERO; m * cols_a];

        for (i, &zi_raw) in sample_z.iter().enumerate() {
            let zi = to_c64(zi_raw);

            if !zi.is_finite() {
                return Err(Error::NonFiniteSample { index: i });
            }

            a[i * cols_a] = C64::ONE;

            for (j, &pj) in poles.iter().enumerate() {
                let diff = zi.sub(pj);

                if diff.abs() == 0.0 {
                    return Err(Error::NonFinite);
                }

                a[i * cols_a + (j + 1)] = C64::ONE.div(diff);
            }
        }

        let rhs: Vec<C64> = sample_h.iter().map(|&c| to_c64(c)).collect();

        if let Some(index) = rhs.iter().position(|c| !c.is_finite()) {
            return Err(Error::NonFiniteSample { index });
        }

        let Some((_, sol)) = qr_factor_and_solve_multi(m, cols_a, &a, entries, &rhs) else {
            return Err(Error::NonFinite);
        };

        let d_matrix: Vec<Complex64> = sol[0..entries].iter().map(|&c| from_c64(c)).collect();
        let mut residues = Vec::with_capacity(k);

        for j in 0..k {
            let row_slice = &sol[(j + 1) * entries..(j + 2) * entries];
            residues.push(row_slice.iter().map(|&c| from_c64(c)).collect());
        }

        Ok(MatrixPoleResidueModel {
            rows: self.rows,
            cols: self.cols,
            poles: poles.into_iter().map(from_c64).collect(),
            residues,
            d_matrix,
        })
    }
}

/// Multi-port shared-pole partial-fraction macromodel
/// $$H(s) = D + \sum_{k=1}^{K} \frac{R_k}{s - p_k}, \qquad D, R_k \in \mathbb{C}^{P \times Q}.$$
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MatrixPoleResidueModel {
    rows: usize,
    cols: usize,
    poles: Vec<Complex64>,
    residues: Vec<Vec<Complex64>>,
    d_matrix: Vec<Complex64>,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for MatrixPoleResidueModel {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct RawModel {
            rows: usize,
            cols: usize,
            poles: Vec<Complex64>,
            residues: Vec<Vec<Complex64>>,
            d_matrix: Vec<Complex64>,
        }

        let raw = RawModel::deserialize(deserializer)?;
        Self::new(raw.rows, raw.cols, raw.poles, raw.residues, raw.d_matrix)
            .map_err(serde::de::Error::custom)
    }
}

impl MatrixPoleResidueModel {
    /// Construct and validate a multi-port shared-pole rational macromodel.
    ///
    /// # Errors
    ///
    /// Rejects zero dimensions, mismatched matrix/residue lengths, or non-finite entries.
    pub fn new(
        rows: usize,
        cols: usize,
        poles: Vec<Complex64>,
        residues: Vec<Vec<Complex64>>,
        d_matrix: Vec<Complex64>,
    ) -> Result<Self, Error> {
        let entries = rows.checked_mul(cols).ok_or(Error::Shape)?;

        if rows == 0 || cols == 0 {
            return Err(Error::Shape);
        }

        if residues.len() != poles.len() || d_matrix.len() != entries {
            return Err(Error::SampleCount {
                expected: entries,
                actual: d_matrix.len(),
            });
        }

        if poles.iter().any(|c| !to_c64(*c).is_finite())
            || d_matrix.iter().any(|c| !to_c64(*c).is_finite())
        {
            return Err(Error::NonFinite);
        }

        for r in &residues {
            if r.len() != entries {
                return Err(Error::SampleCount {
                    expected: entries,
                    actual: r.len(),
                });
            }

            if r.iter().any(|c| !to_c64(*c).is_finite()) {
                return Err(Error::NonFinite);
            }
        }

        Ok(Self {
            rows,
            cols,
            poles,
            residues,
            d_matrix,
        })
    }

    /// Number of matrix rows $P$.
    #[inline]
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Number of matrix columns $Q$.
    #[inline]
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Shared pole vector $p_1, \dots, p_K$.
    #[inline]
    #[must_use]
    pub fn poles(&self) -> &[Complex64] {
        &self.poles
    }

    /// Row-major $P \times Q$ residue matrices $R_1, \dots, R_K$.
    #[inline]
    #[must_use]
    pub fn residues(&self) -> &[Vec<Complex64>] {
        &self.residues
    }

    /// Row-major $P \times Q$ direct feedthrough matrix $D$.
    #[inline]
    #[must_use]
    pub fn d_matrix(&self) -> &[Complex64] {
        &self.d_matrix
    }

    /// Whether every pole lies strictly in the open left half-plane ($\operatorname{Re}(p_k) < 0$).
    #[must_use]
    pub fn is_stable(&self) -> bool {
        self.poles.iter().all(|p| p.re < 0.0)
    }

    /// Evaluate $H(s)$ into row-major buffer `out` (`out.len() == rows * cols`).
    ///
    /// # Errors
    ///
    /// Rejects buffer length mismatch, non-finite inputs, or pole hits.
    pub fn eval_into(&self, s: Complex64, out: &mut [Complex64]) -> Result<(), Error> {
        let entries = self.rows * self.cols;

        if out.len() != entries {
            return Err(Error::SampleCount {
                expected: entries,
                actual: out.len(),
            });
        }

        let sc = to_c64(s);

        if !sc.is_finite() {
            return Err(Error::NonFinite);
        }

        let mut acc: Vec<C64> = self.d_matrix.iter().map(|&c| to_c64(c)).collect();

        for (k, &pk) in self.poles.iter().enumerate() {
            let diff = sc.sub(to_c64(pk));

            if diff.abs() == 0.0 {
                return Err(Error::NonFinite);
            }

            let inv = C64::ONE.div(diff);
            let rk = &self.residues[k];

            for e in 0..entries {
                acc[e] = acc[e].add(to_c64(rk[e]).mul(inv));
            }
        }

        for (e, slot) in out.iter_mut().enumerate() {
            if !acc[e].is_finite() {
                return Err(Error::NonFinite);
            }

            *slot = from_c64(acc[e]);
        }

        Ok(())
    }

    /// Evaluate $H(s)$, returning a row-major $P \times Q$ vector.
    ///
    /// # Errors
    ///
    /// Rejects non-finite inputs or pole hits.
    pub fn eval(&self, s: Complex64) -> Result<Vec<Complex64>, Error> {
        let mut out = vec![Complex64::new(0.0, 0.0); self.rows * self.cols];
        self.eval_into(s, &mut out)?;
        Ok(out)
    }

    /// Evaluate the exact passivity margin and worst singular/eigen direction at
    /// one complex matrix `h` (`n × n` row-major).
    ///
    /// Returns `(margin, u_vec, v_vec)` where:
    /// - For `Scattering`: `margin = 1 - sigma_max`, `sigma_max = Re(u^* H v)`,
    /// - For `Admittance`: `margin = lambda_min`, `lambda_min = Re(v^* H v)`, `u = v`.
    fn matrix_passivity_extremum(
        n: usize,
        h: &[C64],
        mode: PassivityMode,
    ) -> (f64, Vec<C64>, Vec<C64>) {
        match mode {
            PassivityMode::Scattering => {
                // Form Hermitian PSD matrix G = H^* H.
                let mut g = vec![C64::ZERO; n * n];

                for i in 0..n {
                    for j in 0..n {
                        let mut sum = C64::ZERO;

                        for k in 0..n {
                            sum = sum.add(h[k * n + i].conj().mul(h[k * n + j]));
                        }

                        g[i * n + j] = sum;
                    }
                }

                let (vals, vecs) = hermitian_eig_jacobi(n, &g);
                let mut best_col = 0_usize;
                let mut max_lam = f64::NEG_INFINITY;

                for (col, &lam) in vals.iter().enumerate() {
                    if lam > max_lam {
                        max_lam = lam;
                        best_col = col;
                    }
                }

                let sigma_max = max_lam.max(0.0).sqrt();
                let mut v_vec = vec![C64::ZERO; n];

                for r in 0..n {
                    v_vec[r] = vecs[r * n + best_col];
                }

                let mut u_vec = vec![C64::ZERO; n];

                if sigma_max > 0.0 {
                    for r in 0..n {
                        let mut s = C64::ZERO;

                        for c in 0..n {
                            s = s.add(h[r * n + c].mul(v_vec[c]));
                        }

                        u_vec[r] = s.scale(1.0 / sigma_max);
                    }
                } else {
                    u_vec[0] = C64::ONE;
                }

                (1.0 - sigma_max, u_vec, v_vec)
            }
            PassivityMode::Admittance => {
                // Form Hermitian part G = 0.5 * (H + H^*).
                let mut g = vec![C64::ZERO; n * n];

                for i in 0..n {
                    for j in 0..n {
                        g[i * n + j] = h[i * n + j].add(h[j * n + i].conj()).scale(0.5);
                    }
                }

                let (vals, vecs) = hermitian_eig_jacobi(n, &g);
                let mut best_col = 0_usize;
                let mut min_lam = f64::INFINITY;

                for (col, &lam) in vals.iter().enumerate() {
                    if lam < min_lam {
                        min_lam = lam;
                        best_col = col;
                    }
                }

                let mut v_vec = vec![C64::ZERO; n];

                for r in 0..n {
                    v_vec[r] = vecs[r * n + best_col];
                }

                (min_lam, v_vec.clone(), v_vec)
            }
        }
    }

    /// Check passivity across all angular frequencies `omegas` ($s = j\omega$).
    ///
    /// # Errors
    ///
    /// Rejects non-square models, empty `omegas`, non-finite frequencies, or pole hits.
    pub fn check_passivity(
        &self,
        omegas: &[f64],
        mode: PassivityMode,
    ) -> Result<PassivityReport, Error> {
        if self.rows != self.cols || omegas.is_empty() {
            return Err(Error::Shape);
        }

        let n = self.rows;
        let mut h_buf = vec![Complex64::new(0.0, 0.0); n * n];
        let mut worst_margin = f64::INFINITY;
        let mut worst_omega = omegas[0];

        for &w in omegas {
            if !w.is_finite() {
                return Err(Error::NonFinite);
            }

            self.eval_into(Complex64::new(0.0, w), &mut h_buf)?;
            let hc: Vec<C64> = h_buf.iter().map(|&c| to_c64(c)).collect();
            let (margin, _, _) = Self::matrix_passivity_extremum(n, &hc, mode);

            if margin < worst_margin {
                worst_margin = margin;
                worst_omega = w;
            }
        }

        Ok(PassivityReport {
            is_passive: worst_margin >= 0.0,
            worst_omega,
            worst_margin,
        })
    }

    /// Detect whether this model is conjugate-symmetric (real physical circuit:
    /// real $D$ and $R_{\bar{p}} = \overline{R_p}$ for conjugate pole pairs) and
    /// return each pole's conjugate partner index when symmetric.
    fn conjugate_pole_pairs(&self) -> Option<Vec<usize>> {
        let d_scale = self
            .d_matrix
            .iter()
            .map(|c| to_c64(*c).abs())
            .fold(1.0_f64, f64::max);

        if self.d_matrix.iter().any(|c| c.im.abs() > 1e-9 * d_scale) {
            return None;
        }

        let k = self.poles.len();
        let mut pairs = vec![usize::MAX; k];

        for i in 0..k {
            if pairs[i] != usize::MAX {
                continue;
            }

            let pi = to_c64(self.poles[i]);

            if pi.im.abs() <= 1e-10 * pi.abs().max(1.0) {
                pairs[i] = i;
                continue;
            }

            let target = pi.conj();
            let mut found = None;

            for j in (i + 1)..k {
                if pairs[j] == usize::MAX
                    && to_c64(self.poles[j]).sub(target).abs() <= 1e-8 * pi.abs().max(1.0)
                {
                    found = Some(j);
                    break;
                }
            }

            let partner = found?;
            pairs[i] = partner;
            pairs[partner] = i;
        }

        Some(pairs)
    }

    /// Enforce passivity on a square $N \times N$ rational macromodel via weighted
    /// convex half-space projection on $(D, R_1, \dots, R_K)$ minimizing in-band
    /// $L^2(\text{sample\_z})$ perturbation energy.
    ///
    /// Pass `sample_z = &[]` for unweighted Euclidean minimum-norm residue perturbation.
    ///
    /// # Errors
    ///
    /// Rejects non-square models, empty `check_omegas`, non-finite frequencies, or pole hits.
    pub fn enforce_passivity(
        &mut self,
        sample_z: &[Complex64],
        check_omegas: &[f64],
        mode: PassivityMode,
        max_iters: usize,
    ) -> Result<PassivityReport, Error> {
        if self.rows != self.cols || check_omegas.is_empty() {
            return Err(Error::Shape);
        }

        let n = self.rows;
        let entries = n * n;
        let k = self.poles.len();
        let cols_a = k + 1;
        let conj_pairs = self.conjugate_pole_pairs();

        // Optional weighted L2 metric R from QR factorization of the sample Cauchy matrix.
        let metric_r: Option<Vec<C64>> = if sample_z.len() >= cols_a {
            let mut a = vec![C64::ZERO; sample_z.len() * cols_a];
            let mut valid = true;

            for (i, &zi_raw) in sample_z.iter().enumerate() {
                let zi = to_c64(zi_raw);

                if !zi.is_finite() {
                    return Err(Error::NonFiniteSample { index: i });
                }

                a[i * cols_a] = C64::ONE;

                for (j, &pj) in self.poles.iter().enumerate() {
                    let diff = zi.sub(to_c64(pj));

                    if diff.abs() == 0.0 {
                        valid = false;
                        break;
                    }

                    a[i * cols_a + (j + 1)] = C64::ONE.div(diff);
                }

                if !valid {
                    break;
                }
            }

            if valid {
                qr_factor_and_solve_multi(sample_z.len(), cols_a, &a, 0, &[]).map(|(mut r, _)| {
                    // Add tiny diagonal floor so (R^* R)^{-1} is always strictly SPD.
                    let frob = r.iter().map(|c| c.abs_sq()).sum::<f64>().sqrt().max(1.0);
                    let floor = 1e-8 * frob;

                    for i in 0..cols_a {
                        if r[i * cols_a + i].abs() < floor {
                            r[i * cols_a + i] = C64::from_re(floor);
                        }
                    }

                    r
                })
            } else {
                None
            }
        } else {
            None
        };

        let safety_eps = 1e-8_f64;

        // Step 0: Project direct feedthrough D onto the asymptotic (omega -> inf) passive set.
        {
            let dc: Vec<C64> = self.d_matrix.iter().map(|&c| to_c64(c)).collect();
            let (d_margin, _, _) = Self::matrix_passivity_extremum(n, &dc, mode);

            if d_margin < 0.0 {
                match mode {
                    PassivityMode::Scattering => {
                        let scale = (1.0 - safety_eps) / (1.0 - d_margin);

                        for entry in &mut self.d_matrix {
                            *entry = Complex64::new(entry.re * scale, entry.im * scale);
                        }
                    }
                    PassivityMode::Admittance => {
                        let shift = -d_margin + safety_eps;

                        for i in 0..n {
                            self.d_matrix[i * n + i].re += shift;
                        }
                    }
                }
            }
        }

        let mut h_buf = vec![Complex64::new(0.0, 0.0); entries];

        for _iter in 0..max_iters {
            // Find worst passivity violation across all checked frequencies.
            let mut worst_margin = f64::INFINITY;
            let mut worst_omega = check_omegas[0];
            let mut worst_u = Vec::new();
            let mut worst_v = Vec::new();

            for &w in check_omegas {
                if !w.is_finite() {
                    return Err(Error::NonFinite);
                }

                self.eval_into(Complex64::new(0.0, w), &mut h_buf)?;
                let hc: Vec<C64> = h_buf.iter().map(|&c| to_c64(c)).collect();
                let (margin, u_vec, v_vec) = Self::matrix_passivity_extremum(n, &hc, mode);

                if margin < worst_margin {
                    worst_margin = margin;
                    worst_omega = w;
                    worst_u = u_vec;
                    worst_v = v_vec;
                }
            }

            if worst_margin >= 0.0 {
                return Ok(PassivityReport {
                    is_passive: true,
                    worst_omega,
                    worst_margin,
                });
            }

            // Build linear basis vector phi(j * worst_omega) = [1, 1/(jw - p_1), ..., 1/(jw - p_K)].
            let s_worst = C64::new(0.0, worst_omega);
            let mut phi = vec![C64::ONE; cols_a];

            for (j, &pj) in self.poles.iter().enumerate() {
                phi[j + 1] = C64::ONE.div(s_worst.sub(to_c64(pj)));
            }

            // Solve g = W * conj(phi), where W = (R^* R)^{-1} (weighted L2) or I (unweighted).
            let mut g: Vec<C64> = phi.iter().map(|c| c.conj()).collect();

            if let Some(ref r_mat) = metric_r {
                // Forward solve R^* y = conj(phi).
                let mut y = g.clone();
                let mut ok = true;

                for i in 0..cols_a {
                    let mut sum = y[i];

                    for j in 0..i {
                        sum = sum.sub(r_mat[j * cols_a + i].conj().mul(y[j]));
                    }

                    let diag = r_mat[i * cols_a + i].conj();

                    if diag.abs() <= 1e-15 {
                        ok = false;
                        break;
                    }

                    y[i] = sum.div(diag);
                }

                // Back solve R g_w = y.
                if ok {
                    let mut gw = vec![C64::ZERO; cols_a];

                    for i in (0..cols_a).rev() {
                        let mut sum = y[i];

                        for j in (i + 1)..cols_a {
                            sum = sum.sub(r_mat[i * cols_a + j].mul(gw[j]));
                        }

                        let diag = r_mat[i * cols_a + i];

                        if diag.abs() <= 1e-15 {
                            ok = false;
                            break;
                        }

                        gw[i] = sum.div(diag);
                    }

                    if ok && gw.iter().all(|c| c.is_finite()) {
                        let gamma_w: f64 = phi
                            .iter()
                            .zip(gw.iter())
                            .map(|(&p, &gv)| p.mul(gv).re)
                            .sum();

                        if gamma_w > 1e-18 && gamma_w.is_finite() {
                            g = gw;
                        }
                    }
                }
            }

            let gamma: f64 = phi.iter().zip(g.iter()).map(|(&p, &gv)| p.mul(gv).re).sum();

            if gamma <= 1e-30 || !gamma.is_finite() {
                break;
            }

            let excess = (-worst_margin) + safety_eps;
            let eta = excess / gamma;
            let sign = match mode {
                PassivityMode::Scattering => -1.0,
                PassivityMode::Admittance => 1.0,
            };

            // Rank-1 perturbation Delta_H = u * v^*.
            let mut delta_h = vec![C64::ZERO; entries];

            for r in 0..n {
                for c in 0..n {
                    delta_h[r * n + c] = worst_u[r].mul(worst_v[c].conj());
                }
            }

            // Apply exact convex half-space projection step to D and R_1..R_K.
            let step_d = g[0].scale(sign * eta);

            for e in 0..entries {
                let d_new = to_c64(self.d_matrix[e]).add(step_d.mul(delta_h[e]));
                self.d_matrix[e] = from_c64(d_new);
            }

            for j in 0..k {
                let step_r = g[j + 1].scale(sign * eta);

                for e in 0..entries {
                    let r_new = to_c64(self.residues[j][e]).add(step_r.mul(delta_h[e]));
                    self.residues[j][e] = from_c64(r_new);
                }
            }

            // Preserve physical conjugate symmetry (real time-domain impulse response) when present.
            if let Some(ref pairs) = conj_pairs {
                for d in &mut self.d_matrix {
                    d.im = 0.0;
                }

                for (i, &partner) in pairs.iter().enumerate() {
                    if partner == i {
                        for r in &mut self.residues[i] {
                            r.im = 0.0;
                        }
                    } else if i < partner {
                        for e in 0..entries {
                            let ra = to_c64(self.residues[i][e]);
                            let rb = to_c64(self.residues[partner][e]);
                            let avg = ra.add(rb.conj()).scale(0.5);
                            self.residues[i][e] = from_c64(avg);
                            self.residues[partner][e] = from_c64(avg.conj());
                        }
                    }
                }
            }
        }

        self.check_passivity(check_omegas, mode)
    }
}

#[cfg(test)]
mod tests {
    use broomstick_core::Magnitude as _;

    use super::*;

    /// Exact coupled 2-port passive resonant RLC ladder network:
    /// Series arm R1 + s*L1 + 1/(s*C1) between ports 1 & 2, with shunt conductance G_s + s*C_s
    /// at both ports, converted to 50-ohm scattering parameters S(s) = (I - Z0 Y)(I + Z0 Y)^{-1}.
    fn coupled_rlc_2port_s_matrix(s: Complex64) -> [Complex64; 4] {
        let z0 = 50.0_f64;
        let r1 = 12.0;
        let l1 = 1.5;
        let c1 = 0.12;
        let g_shunt = 0.004;
        let c_shunt = 0.08;

        let z_series = Complex64::from(r1) + s * l1 + Complex64::from(1.0) / (s * c1);
        let y_series = Complex64::from(1.0) / z_series;
        let y_shunt = Complex64::from(g_shunt) + s * c_shunt;

        // 2×2 admittance matrix Y = [[y_shunt + y_series, -y_series], [-y_series, y_shunt + y_series]]
        let y11 = y_shunt + y_series;
        let y12 = -y_series;

        // Normalized admittance y_n = Z0 * Y.
        let a = y11 * z0;
        let b = y12 * z0;

        // S = (I - y_n) * (I + y_n)^{-1} for symmetric 2×2:
        // Eigenvalues of y_n are e_even = a + b, e_odd = a - b:
        let s_even = (Complex64::from(1.0) - (a + b)) / (Complex64::from(1.0) + (a + b));
        let s_odd = (Complex64::from(1.0) - (a - b)) / (Complex64::from(1.0) + (a - b));
        let s11 = (s_even + s_odd) * 0.5;
        let s12 = (s_even - s_odd) * 0.5;

        [s11, s12, s12, s11]
    }

    #[test]
    fn vector_aaa_reproduces_coupled_2port_rlc_s_matrix_to_1e_10_and_enforces_passivity() {
        let n_pos = 70_usize;
        let mut s_pts = Vec::with_capacity(2 * n_pos);
        let mut h_pts = Vec::with_capacity(2 * n_pos * 4);
        let mut check_omegas = Vec::with_capacity(2 * n_pos);

        for i in 0..n_pos {
            let w = 0.15 + 12.0 * (i as f64) / ((n_pos - 1) as f64);

            for &signed_w in &[-w, w] {
                let s = Complex64::new(0.0, signed_w);
                s_pts.push(s);
                check_omegas.push(signed_w);
                h_pts.extend_from_slice(&coupled_rlc_2port_s_matrix(s));
            }
        }

        let vaaa =
            VectorAaaApproximant::fit(2, 2, &s_pts, &h_pts, AaaOptions::default().with_tol(1e-12))
                .unwrap();

        assert!(vaaa.max_error() < 1e-11, "max_err={:e}", vaaa.max_error());
        assert!(vaaa.poles().len() <= 8, "poles={}", vaaa.poles().len());

        // Check off-sample frequencies to < 1e-10 across all 4 entries.
        let mut eval_buf = [Complex64::new(0.0, 0.0); 4];

        for &w in &[0.5_f64, 1.73, 3.85, 7.12, 11.4] {
            let s = Complex64::new(0.0, w);
            vaaa.eval_into(s, &mut eval_buf).unwrap();
            let exact = coupled_rlc_2port_s_matrix(s);

            for e in 0..4 {
                assert!(
                    (eval_buf[e] - exact[e]).abs() < 1e-10,
                    "w={w} entry={e}: got={:?}, exact={:?}",
                    eval_buf[e],
                    exact[e]
                );
            }
        }

        // Convert to strictly causal shared-pole MatrixPoleResidueModel and verify passivity.
        let model = vaaa
            .to_matrix_pole_residue_model(&s_pts, &h_pts, StabilityPolicy::MirrorToLhp)
            .unwrap();

        assert!(model.is_stable());

        for &w in &[0.5_f64, 2.35, 6.1, 10.7] {
            let s = Complex64::new(0.0, w);
            let got = model.eval(s).unwrap();
            let exact = coupled_rlc_2port_s_matrix(s);

            for e in 0..4 {
                assert!(
                    (got[e] - exact[e]).abs() < 1e-10,
                    "model w={w} entry={e}: err={:e}",
                    (got[e] - exact[e]).abs()
                );
            }
        }

        let clean_report = model
            .check_passivity(&check_omegas, PassivityMode::Scattering)
            .unwrap();
        assert!(clean_report.is_passive, "report={clean_report:?}");

        // Inject a small non-passive amplification perturbation (+4% gain on D and residues)
        // and verify convex passivity enforcement restores strict passivity!
        let mut perturbed = model.clone();

        for d in &mut perturbed.d_matrix {
            *d *= 1.04;
        }

        for r in &mut perturbed.residues {
            for entry in r {
                *entry *= 1.04;
            }
        }

        let pre_report = perturbed
            .check_passivity(&check_omegas, PassivityMode::Scattering)
            .unwrap();
        assert!(
            !pre_report.is_passive,
            "perturbed network should violate passivity: {pre_report:?}"
        );

        let post_report = perturbed
            .enforce_passivity(&s_pts, &check_omegas, PassivityMode::Scattering, 200)
            .unwrap();
        assert!(
            post_report.is_passive,
            "passivity enforcement failed: {post_report:?}"
        );
        assert!(post_report.worst_margin >= 0.0);

        // Also test Admittance (positive-real) passivity enforcement on a slightly active 2×2 Y-model.
        let p_y = Complex64::new(-1.0, 2.0);
        let y_poles = vec![p_y, p_y.conj()];
        let r_y = vec![
            Complex64::new(0.8, -0.2),
            Complex64::new(-0.3, 0.1),
            Complex64::new(-0.3, 0.1),
            Complex64::new(0.8, -0.2),
        ];
        let r_y_conj: Vec<Complex64> = r_y.iter().map(|c| c.conj()).collect();
        let d_y = vec![
            Complex64::new(-0.05, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(-0.05, 0.0),
        ];

        let mut y_model =
            MatrixPoleResidueModel::new(2, 2, y_poles, vec![r_y, r_y_conj], d_y).unwrap();
        let y_omegas: Vec<f64> = (-40..=40).map(|i| i as f64 * 0.25).collect();
        let y_pre = y_model
            .check_passivity(&y_omegas, PassivityMode::Admittance)
            .unwrap();
        assert!(!y_pre.is_passive);

        let y_post = y_model
            .enforce_passivity(&[], &y_omegas, PassivityMode::Admittance, 150)
            .unwrap();
        assert!(y_post.is_passive, "Y passivity failed: {y_post:?}");
    }
}

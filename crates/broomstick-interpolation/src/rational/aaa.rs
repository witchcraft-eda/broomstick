use alloc::vec;
use alloc::vec::Vec;

#[cfg(feature = "complex")]
use broomstick_complex::Complex64;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use crate::Error;

#[cfg(feature = "complex")]
use super::linalg::eval_barycentric_c64;
use super::linalg::{
    IncrementalQr, eval_barycentric_value_c64, extract_poles_residues_c64,
    smallest_right_singular_vector, solve_complex_ls,
};
use super::{AaaOptions, C64, PoleResidue, PoleResidueModel, StabilityPolicy};

/// Core complex AAA fitting kernel shared by both real `AaaApproximant` and
/// complex `ComplexAaaApproximant`.
struct AaaCore {
    nodes: Vec<C64>,
    num_weights: Vec<C64>,
    den_weights: Vec<C64>,
    max_error: f64,
}

fn fit_aaa_core(z: &[C64], f: &[C64], options: AaaOptions) -> Result<AaaCore, Error> {
    let n = z.len();

    if n < 2 || n != f.len() {
        return Err(Error::SampleCount {
            expected: n.max(2),
            actual: f.len(),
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

    for (idx, (&zi, &fi)) in z.iter().zip(f.iter()).enumerate() {
        if !zi.is_finite() || !fi.is_finite() {
            return Err(Error::NonFiniteSample { index: idx });
        }
    }

    let f_scale = f.iter().map(|c| c.abs()).fold(0.0_f64, f64::max);

    if f_scale == 0.0 {
        return Ok(AaaCore {
            nodes: vec![z[0]],
            num_weights: vec![C64::ZERO],
            den_weights: vec![C64::ONE],
            max_error: 0.0,
        });
    }

    let tol_abs = options.tol * f_scale;
    let max_m = options.max_degree.min(n / 2).max(1);

    // Deduplicate support selection by index into z/f.
    let mut is_support = vec![false; n];
    let mut test_idx: Vec<usize> = (0..n).collect();
    let mut dup_idx: Vec<usize> = Vec::new();
    let mut support_idx: Vec<usize> = Vec::with_capacity(max_m);

    // Initial constant approximant = mean(f).
    let mean_f = f
        .iter()
        .copied()
        .fold(C64::ZERO, C64::add)
        .scale(1.0 / (n as f64));
    let mut r_vals = vec![mean_f; n];

    let mut nodes: Vec<C64> = Vec::with_capacity(max_m);
    let mut f_sup: Vec<C64> = Vec::with_capacity(max_m);
    // Incremental Cauchy columns: cauchy_cols[c][i] = 1 / (z[i] - nodes[c]) for z[i] != nodes[c].
    let mut cauchy_cols: Vec<Vec<C64>> = Vec::with_capacity(max_m);
    let mut num_buf = vec![C64::ZERO; n];
    let mut den_buf = vec![C64::ZERO; n];
    let mut qr = IncrementalQr::new(max_m, n);
    let mut qr_valid = false;

    let mut weights: Vec<C64> = Vec::new();
    let mut max_err = f64::INFINITY;

    for _step in 0..max_m {
        // Select non-support sample with largest residual |f_i - r(z_i)|,
        // breaking exact ties by smallest original sample index for determinism.
        let mut best_pos = None;
        let mut best_orig = usize::MAX;
        let mut best_err = -1.0_f64;

        for (pos, &ti) in test_idx.iter().enumerate() {
            let err = f[ti].sub(r_vals[ti]).abs();

            if err > best_err || (err == best_err && ti < best_orig) {
                best_err = err;
                best_pos = Some(pos);
                best_orig = ti;
            }
        }

        let Some(pick_pos) = best_pos else {
            break;
        };

        let pick = test_idx.swap_remove(pick_pos);
        is_support[pick] = true;

        // Also skip duplicate z coordinates if any exist.
        if nodes.iter().any(|&s| s.sub(z[pick]).abs() == 0.0) {
            dup_idx.push(pick);

            if qr_valid {
                qr_valid = qr.downdate_row(pick_pos);
            }

            continue;
        }

        support_idx.push(pick);
        nodes.push(z[pick]);
        f_sup.push(f[pick]);

        // Append one Cauchy column of O(N) reciprocals for the new support node.
        let s_new = z[pick];
        let mut c_col = vec![C64::ZERO; n];

        for i in 0..n {
            let diff = z[i].sub(s_new);

            if diff.abs() != 0.0 {
                c_col[i] = C64::ONE.div(diff);
            }
        }

        cauchy_cols.push(c_col);

        let m = nodes.len();

        if test_idx.is_empty() {
            weights = vec![C64::ONE; m];
            max_err = 0.0;
            break;
        }

        let rows = test_idx.len();

        if rows < m {
            let mut loewner = vec![C64::ZERO; rows * m];

            for (r, &ti) in test_idx.iter().enumerate() {
                for c in 0..m {
                    loewner[r * m + c] = f[ti].sub(f_sup[c]).mul(cauchy_cols[c][ti]);
                }
            }

            weights = smallest_right_singular_vector(rows, m, &loewner);
            qr_valid = false;
        } else if m == 1 {
            let f0 = f_sup[0];
            let cc0 = &cauchy_cols[0];
            let mut col0 = Vec::with_capacity(rows);

            for &ti in &test_idx {
                col0.push(f[ti].sub(f0).mul(cc0[ti]));
            }

            qr_valid = qr.init_first_col(col0);
            weights = vec![C64::ONE];
        } else {
            if qr_valid {
                qr_valid = qr.downdate_row(pick_pos);
            }

            if qr_valid {
                let fm = f_sup[m - 1];
                let ccm = &cauchy_cols[m - 1];
                let mut col_new = Vec::with_capacity(rows);

                for &ti in &test_idx {
                    col_new.push(f[ti].sub(fm).mul(ccm[ti]));
                }

                qr_valid = qr.append_column(col_new);
                weights = qr.smallest_right_singular_vector();
            } else {
                qr.rebuild_from_cauchy(&test_idx, f, &f_sup, &cauchy_cols);
                qr_valid = true;
                weights = qr.smallest_right_singular_vector();
            }
        }

        // Evaluate r(z_i) on all test points directly from precomputed Cauchy columns (0 divisions).
        num_buf[..rows].fill(C64::ZERO);
        den_buf[..rows].fill(C64::ZERO);

        for c in 0..m {
            let wc = weights[c];
            let nwc = wc.mul(f_sup[c]);
            let cc = &cauchy_cols[c];

            for (r, &ti) in test_idx.iter().enumerate() {
                let cij = cc[ti];
                den_buf[r] = den_buf[r].add(wc.mul(cij));
                num_buf[r] = num_buf[r].add(nwc.mul(cij));
            }
        }

        max_err = 0.0_f64;

        for (r, &ti) in test_idx.iter().enumerate() {
            let den = den_buf[r];
            let val = if den.abs() == 0.0 {
                f[ti]
            } else {
                num_buf[r].div(den)
            };
            r_vals[ti] = val;
            let err = f[ti].sub(val).abs();

            if err > max_err {
                max_err = err;
            }
        }

        r_vals[pick] = f[pick];

        if max_err <= tol_abs {
            break;
        }
    }

    let mut num_w: Vec<C64> = weights
        .iter()
        .zip(f_sup.iter())
        .map(|(&w, &fv)| w.mul(fv))
        .collect();
    let mut den_w = weights;

    // Froissart-doublet cleanup: detect poles with negligible residues and remove
    // their nearest support point, accepting the cleanup pass only if the refit
    // preserves approximation accuracy (avoiding removal of genuine exponentially
    // clustered branch-cut poles such as those of sqrt(x) near x = 0).
    if options.cleanup_tol > 0.0 && nodes.len() >= 2 {
        let res_thresh = options.cleanup_tol * f_scale;

        for _pass in 0..options.max_cleanup_passes {
            if nodes.len() < 2 {
                break;
            }

            let prs = extract_poles_residues_c64(&nodes, &num_w, &den_w);
            let mut bad_support: Vec<usize> = Vec::new();

            for pr in &prs {
                if pr.residue_abs() < res_thresh {
                    let pole = C64::new(pr.pole_re, pr.pole_im);
                    let mut nearest = 0_usize;
                    let mut best_d = f64::INFINITY;

                    for (j, &sj) in nodes.iter().enumerate() {
                        let d = pole.sub(sj).abs();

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

            // Build candidate reduced support set before committing.
            let mut cand_is_support = is_support.clone();
            let mut cand_support_idx = support_idx.clone();
            let mut cand_nodes = nodes.clone();
            let mut cand_f_sup = f_sup.clone();
            let mut cand_col_idx: Vec<usize> = (0..cauchy_cols.len()).collect();

            bad_support.sort_unstable_by(|a, b| b.cmp(a));

            for &idx in &bad_support {
                let orig = cand_support_idx.remove(idx);
                cand_is_support[orig] = false;
                cand_nodes.remove(idx);
                cand_f_sup.remove(idx);
                cand_col_idx.remove(idx);
            }

            let m = cand_nodes.len();
            let cand_test_idx: Vec<usize> = (0..n).filter(|&i| !cand_is_support[i]).collect();

            if cand_test_idx.is_empty() || m == 0 {
                break;
            }

            let rows = cand_test_idx.len();
            let mut loewner = vec![C64::ZERO; rows * m];

            for (r, &ti) in cand_test_idx.iter().enumerate() {
                for c in 0..m {
                    let cij = cauchy_cols[cand_col_idx[c]][ti];
                    loewner[r * m + c] = f[ti].sub(cand_f_sup[c]).mul(cij);
                }
            }

            let cand_den_w = smallest_right_singular_vector(rows, m, &loewner);
            let cand_num_w: Vec<C64> = cand_den_w
                .iter()
                .zip(cand_f_sup.iter())
                .map(|(&w, &fv)| w.mul(fv))
                .collect();

            // Value-only residual evaluation using precomputed Cauchy columns (0 Cauchy divisions).
            num_buf[..rows].fill(C64::ZERO);
            den_buf[..rows].fill(C64::ZERO);

            for c in 0..m {
                let cc = &cauchy_cols[cand_col_idx[c]];
                let nw = cand_num_w[c];
                let dw = cand_den_w[c];

                for (r, &ti) in cand_test_idx.iter().enumerate() {
                    let cij = cc[ti];
                    num_buf[r] = num_buf[r].add(nw.mul(cij));
                    den_buf[r] = den_buf[r].add(dw.mul(cij));
                }
            }

            let mut cand_err = 0.0_f64;

            for (r, &ti) in cand_test_idx.iter().enumerate() {
                let v = num_buf[r].div(den_buf[r]);
                let e = f[ti].sub(v).abs();

                if !e.is_finite() {
                    cand_err = f64::INFINITY;
                    break;
                }

                if e > cand_err {
                    cand_err = e;
                }
            }

            if cand_err.is_finite() {
                for (k, &si) in cand_support_idx.iter().enumerate() {
                    let v = if cand_den_w[k].abs() == 0.0 {
                        C64::new(f64::NAN, f64::NAN)
                    } else {
                        cand_num_w[k].div(cand_den_w[k])
                    };
                    let e = f[si].sub(v).abs();

                    if !e.is_finite() {
                        cand_err = f64::INFINITY;
                        break;
                    }

                    if e > cand_err {
                        cand_err = e;
                    }
                }
            }

            if cand_err.is_finite() {
                for &di in &dup_idx {
                    let v =
                        eval_barycentric_value_c64(&cand_nodes, &cand_num_w, &cand_den_w, z[di]);
                    let e = f[di].sub(v).abs();

                    if !e.is_finite() {
                        cand_err = f64::INFINITY;
                        break;
                    }

                    if e > cand_err {
                        cand_err = e;
                    }
                }
            }

            // Commit cleanup only if approximation quality is preserved.
            if cand_err <= (10.0 * max_err).max(10.0 * tol_abs) {
                is_support = cand_is_support;
                support_idx = cand_support_idx;
                nodes = cand_nodes;
                f_sup = cand_f_sup;
                den_w = cand_den_w;
                num_w = cand_num_w;
                max_err = cand_err;

                for idx in bad_support {
                    cauchy_cols.remove(idx);
                }
            } else {
                break;
            }
        }
    }

    // Optional Lawson minimax IRLS refinement (Nakatsukasa & Trefethen 2020):
    // relaxes num_w independently of den_w * f_sup to drive down L_inf error.
    if options.lawson_iters > 0 && nodes.len() >= 2 && n > 2 * nodes.len() {
        let m = nodes.len();
        let lawson_test_idx: Vec<usize> = (0..n).filter(|&i| !is_support[i]).collect();
        let rows = lawson_test_idx.len();

        if rows >= 2 * m {
            // Gather row-major Cauchy submatrix C[r, c] from precomputed Cauchy columns (0 divisions).
            let mut cauchy = vec![C64::ZERO; rows * m];

            for (r, &ti) in lawson_test_idx.iter().enumerate() {
                let row_off = r * m;

                for c in 0..m {
                    cauchy[row_off + c] = cauchy_cols[c][ti];
                }
            }

            let mut d_weights = vec![1.0 / (rows as f64); rows];
            let mut best_num = num_w.clone();
            let mut best_den = den_w.clone();
            let mut best_linf = max_err;
            let mut mat = vec![C64::ZERO; rows * (2 * m)];

            for _iter in 0..options.lawson_iters {
                // Build weighted linearized matrix W^{1/2} [ C, -diag(f) * C ] * [alpha; beta] ≈ 0.
                for (r, &ti) in lawson_test_idx.iter().enumerate() {
                    let sw = d_weights[r].sqrt();
                    let fr = f[ti];
                    let c_row = &cauchy[r * m..(r + 1) * m];
                    let m_row = &mut mat[r * (2 * m)..(r + 1) * (2 * m)];

                    for c in 0..m {
                        let cr = c_row[c].scale(sw);
                        m_row[c] = cr;
                        m_row[m + c] = fr.mul(cr).neg();
                    }
                }

                let sol = smallest_right_singular_vector(rows, 2 * m, &mat);
                let cand_num = &sol[0..m];
                let cand_den = &sol[m..(2 * m)];

                // Value-only residual evaluation via precomputed Cauchy matrix (0 Cauchy divisions).
                let mut cand_linf = 0.0_f64;
                let mut sum_dw = 0.0_f64;

                for (r, &ti) in lawson_test_idx.iter().enumerate() {
                    let c_row = &cauchy[r * m..(r + 1) * m];
                    let mut num = C64::ZERO;
                    let mut den = C64::ZERO;

                    for c in 0..m {
                        let cij = c_row[c];
                        num = num.add(cand_num[c].mul(cij));
                        den = den.add(cand_den[c].mul(cij));
                    }

                    let v = num.div(den);
                    let err = f[ti].sub(v).abs();

                    if !err.is_finite() {
                        cand_linf = f64::INFINITY;
                        break;
                    }

                    if err > cand_linf {
                        cand_linf = err;
                    }

                    d_weights[r] *= err.max(1e-16 * f_scale);
                    sum_dw += d_weights[r];
                }

                if !cand_linf.is_finite() || sum_dw == 0.0 {
                    break;
                }

                // Check support nodes via exact barycentric limit r(s_k) = alpha_k / beta_k.
                for (k, &si) in support_idx.iter().enumerate() {
                    let v = if cand_den[k].abs() == 0.0 {
                        C64::new(f64::NAN, f64::NAN)
                    } else {
                        cand_num[k].div(cand_den[k])
                    };
                    let err = f[si].sub(v).abs();

                    if !err.is_finite() {
                        cand_linf = f64::INFINITY;
                        break;
                    }

                    if err > cand_linf {
                        cand_linf = err;
                    }
                }

                if cand_linf.is_finite() && cand_linf < best_linf {
                    best_linf = cand_linf;
                    best_num.copy_from_slice(cand_num);
                    best_den.copy_from_slice(cand_den);
                }

                for dw in &mut d_weights {
                    *dw /= sum_dw;
                }
            }

            num_w = best_num;
            den_w = best_den;
            max_err = best_linf;
        }
    }

    Ok(AaaCore {
        nodes,
        num_weights: num_w,
        den_weights: den_w,
        max_error: max_err,
    })
}

/// Filter poles by LHP stability policy and linearly refit `(d, r_1, ..., r_K)`
/// against `(sample_z, sample_f)` via complex QR least squares.
fn build_stable_pole_residue_model(
    raw_prs: &[PoleResidue],
    sample_z: &[C64],
    sample_f: &[C64],
    policy: StabilityPolicy,
) -> Result<PoleResidueModel, Error> {
    if sample_z.is_empty() || sample_z.len() != sample_f.len() {
        return Err(Error::SampleCount {
            expected: sample_z.len().max(1),
            actual: sample_f.len(),
        });
    }

    let mut poles: Vec<C64> = Vec::with_capacity(raw_prs.len());

    for pr in raw_prs {
        let p = match policy {
            StabilityPolicy::DiscardUnstable => {
                if pr.pole_re < 0.0 {
                    C64::new(pr.pole_re, pr.pole_im)
                } else {
                    continue;
                }
            }
            StabilityPolicy::MirrorToLhp => {
                if pr.pole_re < 0.0 {
                    C64::new(pr.pole_re, pr.pole_im)
                } else if pr.pole_re > 0.0 {
                    C64::new(-pr.pole_re, pr.pole_im)
                } else {
                    continue;
                }
            }
        };

        // Deduplicate closely colliding mirrored poles.
        if !poles
            .iter()
            .any(|&q| q.sub(p).abs() <= 1e-10 * p.abs().max(1.0))
        {
            poles.push(p);
        }
    }

    let k = poles.len();
    let m = sample_z.len();
    let cols = k + 1;

    if m < cols {
        return Err(Error::SampleCount {
            expected: cols,
            actual: m,
        });
    }

    // Build m × (k + 1) Cauchy design matrix [ 1, 1/(z_i - p_1), ..., 1/(z_i - p_k) ].
    let mut a = vec![C64::ZERO; m * cols];

    for (i, &zi) in sample_z.iter().enumerate() {
        a[i * cols] = C64::ONE;

        for (j, &pj) in poles.iter().enumerate() {
            let diff = zi.sub(pj);

            if diff.abs() == 0.0 {
                return Err(Error::NonFinite);
            }

            a[i * cols + (j + 1)] = C64::ONE.div(diff);
        }
    }

    let Some(sol) = solve_complex_ls(m, cols, &a, sample_f) else {
        return Err(Error::NonFinite);
    };

    let d_term = sol[0];
    let mut poles_residues = Vec::with_capacity(k);

    for (j, &pj) in poles.iter().enumerate() {
        let rj = sol[j + 1];
        poles_residues.push(PoleResidue {
            pole_re: pj.re,
            pole_im: pj.im,
            res_re: rj.re,
            res_im: rj.im,
        });
    }

    Ok(PoleResidueModel {
        poles_residues,
        d_re: d_term.re,
        d_im: d_term.im,
    })
}

/// Real-valued AAA barycentric rational approximant
/// $$r(x) = \frac{\sum_{j=1}^m \frac{\alpha_j}{x - s_j}}{\sum_{j=1}^m \frac{\beta_j}{x - s_j}}.$$
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct AaaApproximant {
    nodes: Vec<f64>,
    num_weights: Vec<f64>,
    den_weights: Vec<f64>,
    max_error: f64,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for AaaApproximant {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct RawAaa {
            nodes: Vec<f64>,
            num_weights: Vec<f64>,
            den_weights: Vec<f64>,
            max_error: f64,
        }

        let raw = RawAaa::deserialize(deserializer)?;

        if raw.nodes.is_empty()
            || raw.num_weights.len() != raw.nodes.len()
            || raw.den_weights.len() != raw.nodes.len()
        {
            return Err(serde::de::Error::custom(
                "AaaApproximant requires matching non-empty support and weight lengths",
            ));
        }

        if !raw.max_error.is_finite()
            || raw.max_error < 0.0
            || !raw.nodes.iter().all(|v| v.is_finite())
            || !raw.num_weights.iter().all(|v| v.is_finite())
            || !raw.den_weights.iter().all(|v| v.is_finite())
        {
            return Err(serde::de::Error::custom(
                "AaaApproximant contains non-finite values",
            ));
        }

        Ok(Self {
            nodes: raw.nodes,
            num_weights: raw.num_weights,
            den_weights: raw.den_weights,
            max_error: raw.max_error,
        })
    }
}

impl AaaApproximant {
    /// Fit a real AAA barycentric rational approximant to sample pairs `(x, y)`.
    ///
    /// # Errors
    ///
    /// Rejects fewer than 2 samples, mismatched slice lengths, non-finite samples,
    /// or invalid [`AaaOptions`].
    pub fn fit(x: &[f64], y: &[f64], options: AaaOptions) -> Result<Self, Error> {
        let zc: Vec<C64> = x.iter().map(|&v| C64::from_re(v)).collect();
        let fc: Vec<C64> = y.iter().map(|&v| C64::from_re(v)).collect();
        let core = fit_aaa_core(&zc, &fc, options)?;

        // Rotate global complex phase of (num_w, den_w) so real-data weights are purely real.
        let mut best_phase = C64::ONE;
        let mut best_mag = 0.0_f64;

        for &w in &core.den_weights {
            let a = w.abs();

            if a > best_mag {
                best_mag = a;
                best_phase = w.conj().scale(1.0 / a);
            }
        }

        let nodes: Vec<f64> = core.nodes.iter().map(|c| c.re).collect();
        let num_weights: Vec<f64> = core
            .num_weights
            .iter()
            .map(|c| c.mul(best_phase).re)
            .collect();
        let den_weights: Vec<f64> = core
            .den_weights
            .iter()
            .map(|c| c.mul(best_phase).re)
            .collect();

        Ok(Self {
            nodes,
            num_weights,
            den_weights,
            max_error: core.max_error,
        })
    }

    /// Number of support points $m$ (rational type at most $(m - 1, m - 1)$).
    #[inline]
    #[must_use]
    pub fn support_count(&self) -> usize {
        self.nodes.len()
    }

    /// Rational degree $m - 1$.
    #[inline]
    #[must_use]
    pub fn degree(&self) -> usize {
        self.nodes.len().saturating_sub(1)
    }

    /// Support nodes $s_1, \dots, s_m$.
    #[inline]
    #[must_use]
    pub fn support_nodes(&self) -> &[f64] {
        &self.nodes
    }

    /// Barycentric denominator weights $\beta_1, \dots, \beta_m$.
    #[inline]
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.den_weights
    }

    /// Maximum sample approximation error achieved during fitting.
    #[inline]
    #[must_use]
    pub const fn max_error(&self) -> f64 {
        self.max_error
    }

    /// Evaluate $r(x)$ at real coordinate `x` with zero heap allocation.
    ///
    /// # Errors
    ///
    /// Rejects non-finite inputs or pole hits.
    pub fn eval(&self, x: f64) -> Result<f64, Error> {
        if !x.is_finite() {
            return Err(Error::NonFinite);
        }

        let m = self.nodes.len();

        for k in 0..m {
            if x == self.nodes[k] {
                let v = self.num_weights[k] / self.den_weights[k];
                return if v.is_finite() {
                    Ok(v)
                } else {
                    Err(Error::NonFinite)
                };
            }
        }

        let mut num = 0.0_f64;
        let mut den = 0.0_f64;

        for j in 0..m {
            let inv = 1.0 / (x - self.nodes[j]);
            num += self.num_weights[j] * inv;
            den += self.den_weights[j] * inv;
        }

        let val = num / den;

        if val.is_finite() {
            Ok(val)
        } else {
            Err(Error::NonFinite)
        }
    }

    /// Evaluate `(r(x), r'(x))` analytically via the Schneider–Werner barycentric
    /// derivative formula with zero heap allocation.
    ///
    /// # Errors
    ///
    /// Rejects non-finite inputs or pole hits.
    pub fn eval_with_derivative(&self, x: f64) -> Result<(f64, f64), Error> {
        if !x.is_finite() {
            return Err(Error::NonFinite);
        }

        let m = self.nodes.len();

        for k in 0..m {
            if x == self.nodes[k] {
                let val = self.num_weights[k] / self.den_weights[k];
                let mut sum = 0.0_f64;

                for j in 0..m {
                    if j != k {
                        sum += (self.num_weights[j] - val * self.den_weights[j])
                            / (self.nodes[k] - self.nodes[j]);
                    }
                }

                let deriv = sum / self.den_weights[k];

                return if val.is_finite() && deriv.is_finite() {
                    Ok((val, deriv))
                } else {
                    Err(Error::NonFinite)
                };
            }
        }

        let mut num = 0.0_f64;
        let mut den = 0.0_f64;

        for j in 0..m {
            let inv = 1.0 / (x - self.nodes[j]);
            num += self.num_weights[j] * inv;
            den += self.den_weights[j] * inv;
        }

        let val = num / den;
        let mut dnum = 0.0_f64;

        for j in 0..m {
            let inv = 1.0 / (x - self.nodes[j]);
            dnum -= (self.num_weights[j] - val * self.den_weights[j]) * (inv * inv);
        }

        let deriv = dnum / den;

        if val.is_finite() && deriv.is_finite() {
            Ok((val, deriv))
        } else {
            Err(Error::NonFinite)
        }
    }

    /// Extract all finite poles (including complex-conjugate pairs) and their
    /// exact closed-form L'Hôpital residues.
    #[must_use]
    pub fn poles_residues(&self) -> Vec<PoleResidue> {
        let nodes: Vec<C64> = self.nodes.iter().map(|&v| C64::from_re(v)).collect();
        let num_w: Vec<C64> = self.num_weights.iter().map(|&v| C64::from_re(v)).collect();
        let den_w: Vec<C64> = self.den_weights.iter().map(|&v| C64::from_re(v)).collect();

        extract_poles_residues_c64(&nodes, &num_w, &den_w)
    }

    /// Build a strictly LHP-stable [`PoleResidueModel`] by applying `policy` to
    /// extracted poles and linearly refitting `(d, r_k)` against `(sample_x, sample_y)`.
    ///
    /// # Errors
    ///
    /// Rejects invalid sample counts or ill-conditioned Cauchy refit matrices.
    pub fn to_stable_pole_residue_model(
        &self,
        sample_x: &[f64],
        sample_y: &[f64],
        policy: StabilityPolicy,
    ) -> Result<PoleResidueModel, Error> {
        let prs = self.poles_residues();
        let sz: Vec<C64> = sample_x.iter().map(|&v| C64::from_re(v)).collect();
        let sf: Vec<C64> = sample_y.iter().map(|&v| C64::from_re(v)).collect();

        build_stable_pole_residue_model(&prs, &sz, &sf, policy)
    }
}

/// Complex-valued AAA barycentric rational approximant for frequency-domain
/// S-parameter, admittance, and transfer-function macromodeling $H(s)$.
#[cfg(feature = "complex")]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ComplexAaaApproximant {
    nodes: Vec<Complex64>,
    num_weights: Vec<Complex64>,
    den_weights: Vec<Complex64>,
    max_error: f64,
}

#[cfg(all(feature = "complex", feature = "serde"))]
impl<'de> serde::Deserialize<'de> for ComplexAaaApproximant {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct RawComplexAaa {
            nodes: Vec<Complex64>,
            num_weights: Vec<Complex64>,
            den_weights: Vec<Complex64>,
            max_error: f64,
        }

        let raw = RawComplexAaa::deserialize(deserializer)?;

        if raw.nodes.is_empty()
            || raw.num_weights.len() != raw.nodes.len()
            || raw.den_weights.len() != raw.nodes.len()
        {
            return Err(serde::de::Error::custom(
                "ComplexAaaApproximant requires matching non-empty support and weight lengths",
            ));
        }

        let all_finite = |s: &[Complex64]| s.iter().all(|c| c.re.is_finite() && c.im.is_finite());

        if !raw.max_error.is_finite()
            || raw.max_error < 0.0
            || !all_finite(&raw.nodes)
            || !all_finite(&raw.num_weights)
            || !all_finite(&raw.den_weights)
        {
            return Err(serde::de::Error::custom(
                "ComplexAaaApproximant contains non-finite values",
            ));
        }

        Ok(Self {
            nodes: raw.nodes,
            num_weights: raw.num_weights,
            den_weights: raw.den_weights,
            max_error: raw.max_error,
        })
    }
}

#[cfg(feature = "complex")]
impl ComplexAaaApproximant {
    /// Fit a complex AAA barycentric rational approximant to sample pairs `(z, f)`.
    ///
    /// # Errors
    ///
    /// Rejects fewer than 2 samples, mismatched lengths, non-finite samples, or
    /// invalid [`AaaOptions`].
    pub fn fit(z: &[Complex64], f: &[Complex64], options: AaaOptions) -> Result<Self, Error> {
        let zc: Vec<C64> = z.iter().map(|&c| C64::new(c.re, c.im)).collect();
        let fc: Vec<C64> = f.iter().map(|&c| C64::new(c.re, c.im)).collect();
        let core = fit_aaa_core(&zc, &fc, options)?;

        Ok(Self {
            nodes: core
                .nodes
                .iter()
                .map(|c| Complex64::new(c.re, c.im))
                .collect(),
            num_weights: core
                .num_weights
                .iter()
                .map(|c| Complex64::new(c.re, c.im))
                .collect(),
            den_weights: core
                .den_weights
                .iter()
                .map(|c| Complex64::new(c.re, c.im))
                .collect(),
            max_error: core.max_error,
        })
    }

    /// Number of support points $m$.
    #[inline]
    #[must_use]
    pub fn support_count(&self) -> usize {
        self.nodes.len()
    }

    /// Rational degree $m - 1$.
    #[inline]
    #[must_use]
    pub fn degree(&self) -> usize {
        self.nodes.len().saturating_sub(1)
    }

    /// Support nodes $s_1, \dots, s_m$.
    #[inline]
    #[must_use]
    pub fn support_nodes(&self) -> &[Complex64] {
        &self.nodes
    }

    /// Maximum sample approximation error achieved during fitting.
    #[inline]
    #[must_use]
    pub const fn max_error(&self) -> f64 {
        self.max_error
    }

    /// Evaluate $r(z)$ at complex coordinate `z` with zero heap allocation.
    ///
    /// # Errors
    ///
    /// Rejects non-finite inputs or pole hits.
    pub fn eval(&self, z: Complex64) -> Result<Complex64, Error> {
        let zc = C64::new(z.re, z.im);

        if !zc.is_finite() {
            return Err(Error::NonFinite);
        }

        let m = self.nodes.len();

        for k in 0..m {
            let sk = C64::new(self.nodes[k].re, self.nodes[k].im);

            if zc.sub(sk).abs() == 0.0 {
                let dw = C64::new(self.den_weights[k].re, self.den_weights[k].im);

                if dw.abs() == 0.0 {
                    return Err(Error::NonFinite);
                }

                let nw = C64::new(self.num_weights[k].re, self.num_weights[k].im);
                let val = nw.div(dw);

                return if val.is_finite() {
                    Ok(Complex64::new(val.re, val.im))
                } else {
                    Err(Error::NonFinite)
                };
            }
        }

        let mut num = C64::ZERO;
        let mut den = C64::ZERO;

        for j in 0..m {
            let sj = C64::new(self.nodes[j].re, self.nodes[j].im);
            let nw = C64::new(self.num_weights[j].re, self.num_weights[j].im);
            let dw = C64::new(self.den_weights[j].re, self.den_weights[j].im);
            let inv = C64::ONE.div(zc.sub(sj));
            num = num.add(nw.mul(inv));
            den = den.add(dw.mul(inv));
        }

        let val = num.div(den);

        if val.is_finite() {
            Ok(Complex64::new(val.re, val.im))
        } else {
            Err(Error::NonFinite)
        }
    }

    /// Evaluate `(r(z), r'(z))` analytically at complex coordinate `z`.
    ///
    /// # Errors
    ///
    /// Rejects non-finite inputs or pole hits.
    pub fn eval_with_derivative(&self, z: Complex64) -> Result<(Complex64, Complex64), Error> {
        let zc = C64::new(z.re, z.im);

        if !zc.is_finite() {
            return Err(Error::NonFinite);
        }

        let nodes: Vec<C64> = self.nodes.iter().map(|&c| C64::new(c.re, c.im)).collect();
        let num_w: Vec<C64> = self
            .num_weights
            .iter()
            .map(|&c| C64::new(c.re, c.im))
            .collect();
        let den_w: Vec<C64> = self
            .den_weights
            .iter()
            .map(|&c| C64::new(c.re, c.im))
            .collect();
        let (v, d) = eval_barycentric_c64(&nodes, &num_w, &den_w, zc);

        if v.is_finite() && d.is_finite() {
            Ok((Complex64::new(v.re, v.im), Complex64::new(d.re, d.im)))
        } else {
            Err(Error::NonFinite)
        }
    }

    /// Extract all finite poles and exact closed-form L'Hôpital residues.
    #[must_use]
    pub fn poles_residues(&self) -> Vec<PoleResidue> {
        let nodes: Vec<C64> = self.nodes.iter().map(|&c| C64::new(c.re, c.im)).collect();
        let num_w: Vec<C64> = self
            .num_weights
            .iter()
            .map(|&c| C64::new(c.re, c.im))
            .collect();
        let den_w: Vec<C64> = self
            .den_weights
            .iter()
            .map(|&c| C64::new(c.re, c.im))
            .collect();

        extract_poles_residues_c64(&nodes, &num_w, &den_w)
    }

    /// Build a strictly LHP-stable [`PoleResidueModel`] by applying `policy` to
    /// extracted poles and linearly refitting `(d, r_k)` against `(sample_z, sample_f)`.
    ///
    /// # Errors
    ///
    /// Rejects invalid sample counts or ill-conditioned Cauchy refit matrices.
    pub fn to_stable_pole_residue_model(
        &self,
        sample_z: &[Complex64],
        sample_f: &[Complex64],
        policy: StabilityPolicy,
    ) -> Result<PoleResidueModel, Error> {
        let prs = self.poles_residues();
        let sz: Vec<C64> = sample_z.iter().map(|&c| C64::new(c.re, c.im)).collect();
        let sf: Vec<C64> = sample_f.iter().map(|&c| C64::new(c.re, c.im)).collect();

        build_stable_pole_residue_model(&prs, &sz, &sf, policy)
    }
}

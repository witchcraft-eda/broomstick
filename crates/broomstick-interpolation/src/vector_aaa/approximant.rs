use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex64;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use crate::Error;
use crate::rational::{AaaOptions, C64, StabilityPolicy, smallest_right_singular_vector};

use super::passivity::MatrixPoleResidueModel;
use super::{extract_shared_poles_c64, from_c64, qr_factor_and_solve_multi, to_c64};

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

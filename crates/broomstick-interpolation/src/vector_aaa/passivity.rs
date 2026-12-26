use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex64;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use crate::Error;
use crate::rational::C64;

use super::{
    PassivityMode, PassivityReport, from_c64, hermitian_eig_jacobi, qr_factor_and_solve_multi,
    to_c64,
};

/// Multi-port shared-pole partial-fraction macromodel
/// $$H(s) = D + \sum_{k=1}^{K} \frac{R_k}{s - p_k}, \qquad D, R_k \in \mathbb{C}^{P \times Q}.$$
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MatrixPoleResidueModel {
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) poles: Vec<Complex64>,
    pub(super) residues: Vec<Vec<Complex64>>,
    pub(super) d_matrix: Vec<Complex64>,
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

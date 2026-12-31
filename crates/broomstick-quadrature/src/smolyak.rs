//! High-dimensional isotropic and anisotropic **Smolyak sparse-grid quadrature**
//! scaling cleanly to `D = 20..200` dimensions with automatic duplicate-node
//! coalescing.
//!
//! Supported 1D quadrature families (freely mixable across dimensions):
//! - Nested **Clenshaw–Curtis** (`1, 3, 5, 9, 17, 33, ...` nodes),
//! - Nested **Kronrod–Patterson (Gauss–Patterson)** (`1, 3, 7, 15, 31` nodes,
//!   exact up to polynomial degrees `1, 5, 11, 23, 47`),
//! - Golub–Welsch **Gauss–Legendre**, probabilist **Gauss–Hermite**, generalized
//!   **Gauss–Laguerre**, and **Gauss–Jacobi** rules (matching every Wiener–Askey
//!   [`DistributionSpec`]).
//!
//! Uses the exact $\Delta_k = U_k - U_{k-1}$ combination operator with sparse
//! coordinate keys (avoiding binomial-coefficient overflow at high dimensions)
//! and bridges directly into [`broomstick_stats::SparsePce::fit_from_quadrature`].

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};
use broomstick_stats::{DistributionSpec, SparsePce, SparseTruncation, StatsError};
use broomstick_sum::{Neumaier, SumAlgorithm};

use crate::gaussian::{
    GaussianRule, gauss_hermite_probabilist_rule, gauss_jacobi_rule, gauss_laguerre_rule,
    gauss_legendre_rule,
};
use crate::{CallbackError, Error};

/// Maximum dimension supported by [`SmolyakGrid`].
pub const SMOLYAK_GRID_MAX_DIM: usize = 200;

/// Maximum Smolyak level supported by [`SmolyakGrid`].
pub const SMOLYAK_GRID_MAX_LEVEL: usize = 12;

/// Maximum level supported by nested [`gauss_patterson_rule`] (`0..=4` => `1, 3, 7, 15, 31` points).
pub const GAUSS_PATTERSON_MAX_LEVEL: usize = 4;

/// Default safety cap on unique coalesced sparse-grid nodes.
const MAX_SMOLYAK_GRID_NODES: usize = 250_000;

// ============================================================================
// 1. Nested 1D Rules: Clenshaw–Curtis & Self-Derived Gauss–Patterson
// ============================================================================

/// Generate the 0-based nested **Clenshaw–Curtis** rule on $[-1, 1]$ with
/// standard Lebesgue weights summing to `2.0`.
///
/// - `level == 0`: 1 midpoint (`x = 0.0`, `w = 2.0`), exact for degree $\le 1$.
/// - `level >= 1`: $2^{\text{level}} + 1$ nested Chebyshev–Lobatto nodes
///   $x_j = -\cos(\pi j / 2^{\text{level}})$, exact for degree $\le 2^{\text{level}}$.
///
/// # Errors
///
/// Returns [`Error::InvalidDomain`] if `level > 12`.
pub fn clenshaw_curtis_rule(level: usize) -> Result<GaussianRule, Error> {
    if level > SMOLYAK_GRID_MAX_LEVEL {
        return Err(Error::InvalidDomain);
    }

    if level == 0 {
        return Ok(GaussianRule::from_raw(vec![0.0], vec![2.0]));
    }

    let order = 1_usize << level;
    let n_f = order as f64;
    let half_n = order / 2;

    let mut nodes = Vec::with_capacity(order + 1);
    let mut weights = Vec::with_capacity(order + 1);

    for j in 0..=order {
        let theta = core::f64::consts::PI * (j as f64) / n_f;
        let x = if j == half_n { 0.0 } else { -theta.cos() };
        nodes.push(x);

        let mut inner = 0.0_f64;

        for m in 1..=half_n {
            let b_m = if 2 * m == order { 1.0 } else { 2.0 };
            let mf = m as f64;
            let angle = core::f64::consts::TAU * ((m * j) as f64) / n_f;
            inner += (b_m / (4.0 * mf * mf - 1.0)) * angle.cos();
        }

        let c_j = if j == 0 || j == order { 1.0 } else { 2.0 };
        weights.push((c_j / n_f) * (1.0 - inner));
    }

    // Enforce exact anti-symmetry of nodes and symmetry of weights.
    for j in 0..half_n {
        let mirror = order - j;
        let x = 0.5 * (nodes[mirror] - nodes[j]);
        let w = f64::midpoint(weights[j], weights[mirror]);
        nodes[j] = -x;
        nodes[mirror] = x;
        weights[j] = w;
        weights[mirror] = w;
    }

    nodes[half_n] = 0.0;

    Ok(GaussianRule::from_raw(nodes, weights))
}

/// Evaluate Legendre polynomials $P_0(x), \dots, P_{\text{deg}}(x)$ via exact
/// three-term recurrence.
fn eval_legendre_into(x: f64, deg: usize, out: &mut [f64]) {
    out[0] = 1.0;

    if deg == 0 {
        return;
    }

    out[1] = x;

    for k in 2..=deg {
        let kf = k as f64;
        out[k] = ((2.0 * kf - 1.0) * x * out[k - 1] - (kf - 1.0) * out[k - 2]) / kf;
    }
}

/// Evaluate Legendre polynomials $P_0 \dots P_{\text{deg}}$ and their exact
/// derivatives $P'_0 \dots P'_{\text{deg}}$ via division-free recurrence
/// $P'_k(x) = P'_{k-2}(x) + (2k - 1) P_{k-1}(x)$.
fn eval_legendre_and_deriv_into(x: f64, deg: usize, p: &mut [f64], dp: &mut [f64]) {
    eval_legendre_into(x, deg, p);
    dp[0] = 0.0;

    if deg == 0 {
        return;
    }

    dp[1] = 1.0;

    for k in 2..=deg {
        let kf = k as f64;
        dp[k] = dp[k - 2] + (2.0 * kf - 1.0) * p[k - 1];
    }
}

/// Solve a small dense linear system $A x = b$ ($n \times n$, row-major) using
/// Gaussian elimination with partial pivoting.
fn solve_dense_linear(n: usize, a: &mut [f64], b: &mut [f64]) -> Result<Vec<f64>, Error> {
    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_abs = a[col * n + col].abs();

        for row in (col + 1)..n {
            let v = a[row * n + col].abs();

            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = row;
            }
        }

        if !pivot_abs.is_finite() || pivot_abs <= 1e-15 {
            return Err(Error::InvalidDomain);
        }

        if pivot_row != col {
            for j in col..n {
                a.swap(col * n + j, pivot_row * n + j);
            }

            b.swap(col, pivot_row);
        }

        let pivot = a[col * n + col];

        for row in (col + 1)..n {
            let factor = a[row * n + col] / pivot;
            a[row * n + col] = 0.0;

            for j in (col + 1)..n {
                a[row * n + j] -= factor * a[col * n + j];
            }

            b[row] -= factor * b[col];
        }
    }

    let mut x = vec![0.0_f64; n];

    for row in (0..n).rev() {
        let mut sum = b[row];

        for j in (row + 1)..n {
            sum -= a[row * n + j] * x[j];
        }

        let val = sum / a[row * n + row];

        if !val.is_finite() {
            return Err(Error::Overflow);
        }

        x[row] = val;
    }

    Ok(x)
}

/// Evaluate the even Stieltjes polynomial $E(x) = P_{2 k_e}(x) + \sum_{j=0}^{k_e-1} c_j P_{2j}(x)$
/// and its derivative $E'(x)$.
fn eval_stieltjes(x: f64, coeffs: &[f64], p: &mut [f64], dp: &mut [f64]) -> (f64, f64) {
    let k_e = coeffs.len();
    let deg = 2 * k_e;
    eval_legendre_and_deriv_into(x, deg, p, dp);

    let mut val = p[deg];
    let mut dval = dp[deg];

    for (j, &c) in coeffs.iter().enumerate() {
        val += c * p[2 * j];
        dval += c * dp[2 * j];
    }

    (val, dval)
}

/// Find the unique simple root of the Stieltjes polynomial strictly inside `(left, right)`
/// using safeguarded Newton–bisection.
fn find_interlaced_root(
    left: f64,
    right: f64,
    coeffs: &[f64],
    p: &mut [f64],
    dp: &mut [f64],
) -> Result<f64, Error> {
    let mut lo = left;
    let mut hi = right;
    let (mut f_lo, _) = eval_stieltjes(lo, coeffs, p, dp);
    let (f_hi, _) = eval_stieltjes(hi, coeffs, p, dp);

    // Pull inward slightly if an endpoint sits near a previous node where f_lo/f_hi could be tiny.
    if f_lo == 0.0 {
        return Ok(lo);
    }

    if f_hi == 0.0 {
        return Ok(hi);
    }

    if (f_lo > 0.0) == (f_hi > 0.0) {
        return Err(Error::InvalidDomain);
    }

    let mut x = f64::midpoint(lo, hi);

    for _ in 0..80 {
        let (fx, dfx) = eval_stieltjes(x, coeffs, p, dp);

        if fx.abs() <= 1e-15 || (hi - lo) <= 1e-15 * (1.0 + x.abs()) {
            return Ok(x);
        }

        if (fx > 0.0) == (f_lo > 0.0) {
            lo = x;
            f_lo = fx;
        } else {
            hi = x;
        }

        let newton = if dfx.abs() > 1e-15 {
            x - fx / dfx
        } else {
            f64::NAN
        };

        if newton.is_finite() && newton > lo && newton < hi {
            x = newton;
        } else {
            x = f64::midpoint(lo, hi);
        }
    }

    Ok(x)
}

/// Generate the 0-based nested **Gauss–Patterson (Kronrod–Patterson)** rule on
/// $[-1, 1]$ with standard Lebesgue weights summing to `2.0`.
///
/// Nodes are strictly nested across levels ($P_0 \subset P_1 \subset P_2 \subset P_3 \subset P_4$)
/// and derived directly from Patterson's Stieltjes orthogonality equations to
/// full `f64` precision:
///
/// | `level` | Nodes $n$ | Exact polynomial degree |
/// |--------:|----------:|------------------------:|
/// | `0`     | `1`       | `1`                     |
/// | `1`     | `3`       | `5`                     |
/// | `2`     | `7`       | `11`                    |
/// | `3`     | `15`      | `23`                    |
/// | `4`     | `31`      | `47`                    |
///
/// # Errors
///
/// Returns [`Error::InvalidDomain`] if `level > 4`.
pub fn gauss_patterson_rule(level: usize) -> Result<GaussianRule, Error> {
    if level > GAUSS_PATTERSON_MAX_LEVEL {
        return Err(Error::InvalidDomain);
    }

    if level == 0 {
        return Ok(GaussianRule::from_raw(vec![0.0], vec![2.0]));
    }

    let gl3_x = (3.0_f64 / 5.0_f64).sqrt();

    if level == 1 {
        return Ok(GaussianRule::from_raw(
            vec![-gl3_x, 0.0, gl3_x],
            vec![5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0],
        ));
    }

    // Iteratively compute Kronrod–Patterson Stieltjes extensions: 3 -> 7 -> 15 -> 31 nodes.
    let mut pos = vec![gl3_x];

    for _step in 2..=level {
        let m = pos.len();
        let k_e = m + 1;
        let max_leg_deg = 2 * k_e;

        // Integrand degree <= 3 * (2m + 1) + 1 = 6m + 4, so n_q = 3m + 5 is exact.
        let gl = gauss_legendre_rule(3 * m + 5)?;
        let omega_scale = (1_u64 << (2 * m)) as f64;

        let mut a = vec![0.0_f64; k_e * k_e];
        let mut b = vec![0.0_f64; k_e];
        let mut p_buf = vec![0.0_f64; max_leg_deg + 1];

        for (&xq, &wq) in gl.nodes().iter().zip(gl.weights().iter()) {
            let x2 = xq * xq;
            let mut omega = omega_scale * xq;

            for &xr in &pos {
                omega *= x2 - xr * xr;
            }

            let w_omega = wq * omega;
            eval_legendre_into(xq, max_leg_deg, &mut p_buf);

            for i in 0..k_e {
                let p_odd = p_buf[2 * i + 1];
                let wp = w_omega * p_odd;

                for j in 0..k_e {
                    a[i * k_e + j] += wp * p_buf[2 * j];
                }

                b[i] -= wp * p_buf[max_leg_deg];
            }
        }

        let stieltjes_coeffs = solve_dense_linear(k_e, &mut a, &mut b)?;
        let mut dp_buf = vec![0.0_f64; max_leg_deg + 1];
        let mut new_roots = Vec::with_capacity(k_e);

        // Kronrod–Patterson interlacing guarantees one root in each (pos[r-1], pos[r])
        // with sentinel endpoints 0.0 and 1.0.
        for r in 0..k_e {
            let left = if r == 0 { 0.0 } else { pos[r - 1] };
            let right = if r == m { 1.0 } else { pos[r] };
            let root =
                find_interlaced_root(left, right, &stieltjes_coeffs, &mut p_buf, &mut dp_buf)?;
            new_roots.push(root);
        }

        pos.extend(new_roots);
        pos.sort_by(f64::total_cmp);
    }

    // Solve exact positive weights from the (K + 1) x (K + 1) even-Legendre moment system.
    let k_pos = pos.len();
    let n_eq = k_pos + 1;
    let max_even_deg = 2 * k_pos;

    let mut mat = vec![0.0_f64; n_eq * n_eq];
    let mut rhs = vec![0.0_f64; n_eq];
    rhs[0] = 2.0;

    let mut p_buf = vec![0.0_f64; max_even_deg + 1];

    // Column 0: node x = 0.0.
    eval_legendre_into(0.0, max_even_deg, &mut p_buf);

    for i in 0..n_eq {
        mat[i * n_eq] = p_buf[2 * i];
    }

    // Columns 1..=k_pos: symmetric node pairs +-pos[j - 1].
    for j in 0..k_pos {
        eval_legendre_into(pos[j], max_even_deg, &mut p_buf);

        for i in 0..n_eq {
            mat[i * n_eq + (j + 1)] = 2.0 * p_buf[2 * i];
        }
    }

    let half_weights = solve_dense_linear(n_eq, &mut mat, &mut rhs)?;

    if !half_weights.iter().all(|&w| w.is_finite() && w > 0.0) {
        return Err(Error::InvalidDomain);
    }

    let total_n = 2 * k_pos + 1;
    let mut nodes = Vec::with_capacity(total_n);
    let mut weights = Vec::with_capacity(total_n);

    for j in (0..k_pos).rev() {
        nodes.push(-pos[j]);
        weights.push(half_weights[j + 1]);
    }

    nodes.push(0.0);
    weights.push(half_weights[0]);

    for j in 0..k_pos {
        nodes.push(pos[j]);
        weights.push(half_weights[j + 1]);
    }

    Ok(GaussianRule::from_raw(nodes, weights))
}

// ============================================================================
// 2. Generalized High-Dimensional Isotropic & Anisotropic SmolyakGrid
// ============================================================================

/// 1D probability-weighted quadrature family for a single axis of a [`SmolyakGrid`].
///
/// Every rule normalizes its weights to sum to `1.0` (expectation measure
/// $\mathbb{E}[f(X)]$), allowing arbitrary mixed distributions across dimensions
/// and seamless projection into [`SparsePce`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SmolyakRule1d {
    /// Nested Clenshaw–Curtis rule for $\mathcal{U}[\text{lower}, \text{upper}]$
    /// ($m(0) = 1$, $m(k) = 2^k + 1$).
    ClenshawCurtis {
        /// Lower interval endpoint.
        lower: f64,
        /// Upper interval endpoint (`> lower`).
        upper: f64,
    },
    /// Nested Kronrod–Patterson (Gauss–Patterson) rule for $\mathcal{U}[\text{lower}, \text{upper}]$
    /// ($m(k) = 2^{k+1} - 1 \in \{1, 3, 7, 15, 31\}$, exact for degrees `1, 5, 11, 23, 47`;
    /// supports levels up to `5`).
    GaussPatterson {
        /// Lower interval endpoint.
        lower: f64,
        /// Upper interval endpoint (`> lower`).
        upper: f64,
    },
    /// Golub–Welsch Gauss–Legendre rule for $\mathcal{U}[\text{lower}, \text{upper}]$
    /// with linear growth $n_k = 2 k + 1$ (exact for degrees up to $4 k + 1$).
    GaussLegendre {
        /// Lower interval endpoint.
        lower: f64,
        /// Upper interval endpoint (`> lower`).
        upper: f64,
    },
    /// Golub–Welsch probabilist Gauss–Hermite rule for $\mathcal{N}(\text{mean}, \text{std\_dev}^2)$
    /// with $n_k = 2 k + 1$.
    GaussHermite {
        /// Distribution mean $\mu$.
        mean: f64,
        /// Distribution standard deviation $\sigma > 0$.
        std_dev: f64,
    },
    /// Golub–Welsch generalized Gauss–Laguerre rule for
    /// $\mathrm{Gamma}(\text{shape} = \alpha + 1, \text{scale})$ ($\alpha > -1, \text{scale} > 0$)
    /// with $n_k = 2 k + 1$.
    GaussLaguerre {
        /// Generalized Laguerre parameter $\alpha > -1$ (`0.0` for Exponential).
        alpha: f64,
        /// Positive scale parameter $\theta > 0$.
        scale: f64,
    },
    /// Golub–Welsch Gauss–Jacobi rule with weight $(1 - \xi)^\alpha (1 + \xi)^\beta$
    /// mapped onto $[\text{lower}, \text{upper}]$ ($\alpha > -1, \beta > -1$) with $n_k = 2 k + 1$.
    GaussJacobi {
        /// Jacobi exponent $\alpha > -1$ on $(1 - \xi)^\alpha$.
        alpha: f64,
        /// Jacobi exponent $\beta > -1$ on $(1 + \xi)^\beta$.
        beta: f64,
        /// Lower interval endpoint.
        lower: f64,
        /// Upper interval endpoint (`> lower`).
        upper: f64,
    },
    /// Exact Wiener–Askey Golub–Welsch rule matching a [`DistributionSpec`].
    FromDistribution(DistributionSpec),
}

impl SmolyakRule1d {
    /// Nested Clenshaw–Curtis rule on `[lower, upper]`.
    #[inline]
    #[must_use]
    pub const fn clenshaw_curtis(lower: f64, upper: f64) -> Self {
        Self::ClenshawCurtis { lower, upper }
    }

    /// Nested Gauss–Patterson rule on `[lower, upper]`.
    #[inline]
    #[must_use]
    pub const fn gauss_patterson(lower: f64, upper: f64) -> Self {
        Self::GaussPatterson { lower, upper }
    }

    /// Golub–Welsch Gauss–Legendre rule on `[lower, upper]`.
    #[inline]
    #[must_use]
    pub const fn gauss_legendre(lower: f64, upper: f64) -> Self {
        Self::GaussLegendre { lower, upper }
    }

    /// Golub–Welsch probabilist Gauss–Hermite rule for $\mathcal{N}(\text{mean}, \text{std\_dev}^2)$.
    #[inline]
    #[must_use]
    pub const fn gauss_hermite(mean: f64, std_dev: f64) -> Self {
        Self::GaussHermite { mean, std_dev }
    }

    /// Golub–Welsch generalized Gauss–Laguerre rule for $\mathrm{Gamma}(\alpha + 1, \text{scale})$.
    #[inline]
    #[must_use]
    pub const fn gauss_laguerre(alpha: f64, scale: f64) -> Self {
        Self::GaussLaguerre { alpha, scale }
    }

    /// Golub–Welsch Gauss–Jacobi rule on `[lower, upper]`.
    #[inline]
    #[must_use]
    pub const fn gauss_jacobi(alpha: f64, beta: f64, lower: f64, upper: f64) -> Self {
        Self::GaussJacobi {
            alpha,
            beta,
            lower,
            upper,
        }
    }

    /// Exact Wiener–Askey Golub–Welsch rule matching `spec`.
    #[inline]
    #[must_use]
    pub const fn from_distribution(spec: DistributionSpec) -> Self {
        Self::FromDistribution(spec)
    }

    fn validate(self) -> Result<(), Error> {
        match self {
            Self::ClenshawCurtis { lower, upper }
            | Self::GaussPatterson { lower, upper }
            | Self::GaussLegendre { lower, upper } => {
                if !lower.is_finite() || !upper.is_finite() {
                    return Err(Error::NonFinite);
                }

                if upper <= lower {
                    return Err(Error::InvalidDomain);
                }

                Ok(())
            }
            Self::GaussHermite { mean, std_dev } => {
                if !mean.is_finite() || !std_dev.is_finite() {
                    return Err(Error::NonFinite);
                }

                if std_dev <= 0.0 {
                    return Err(Error::InvalidDomain);
                }

                Ok(())
            }
            Self::GaussLaguerre { alpha, scale } => {
                if !alpha.is_finite() || !scale.is_finite() {
                    return Err(Error::NonFinite);
                }

                if alpha <= -1.0 || scale <= 0.0 {
                    return Err(Error::InvalidDomain);
                }

                Ok(())
            }
            Self::GaussJacobi {
                alpha,
                beta,
                lower,
                upper,
            } => {
                if !alpha.is_finite()
                    || !beta.is_finite()
                    || !lower.is_finite()
                    || !upper.is_finite()
                {
                    return Err(Error::NonFinite);
                }

                if alpha <= -1.0 || beta <= -1.0 || upper <= lower {
                    return Err(Error::InvalidDomain);
                }

                Ok(())
            }
            Self::FromDistribution(spec) => spec.validate().map_err(|_| Error::InvalidDomain),
        }
    }

    /// Build 0-based level-`k` probability-weighted 1D rule `(x_i, w_i)` ($\sum w_i = 1$).
    fn rule_1d_prob(self, k: usize) -> Result<Vec<(f64, f64)>, Error> {
        self.validate()?;

        match self {
            Self::ClenshawCurtis { lower, upper } => {
                let rule = clenshaw_curtis_rule(k)?;
                Ok(map_interval_prob(&rule, lower, upper))
            }
            Self::GaussPatterson { lower, upper } => {
                let rule = gauss_patterson_rule(k)?;
                Ok(map_interval_prob(&rule, lower, upper))
            }
            Self::GaussLegendre { lower, upper } => {
                let rule = gauss_legendre_rule(2 * k + 1)?;
                Ok(map_interval_prob(&rule, lower, upper))
            }
            Self::GaussHermite { mean, std_dev } => {
                let rule = gauss_hermite_probabilist_rule(2 * k + 1)?;
                Ok(rule
                    .nodes()
                    .iter()
                    .zip(rule.weights().iter())
                    .map(|(&z, &w)| (mean + std_dev * z, w))
                    .collect())
            }
            Self::GaussLaguerre { alpha, scale } => {
                let rule = gauss_laguerre_rule(2 * k + 1, alpha)?;
                normalize_and_map(&rule, |xi| scale * xi)
            }
            Self::GaussJacobi {
                alpha,
                beta,
                lower,
                upper,
            } => {
                let rule = gauss_jacobi_rule(2 * k + 1, alpha, beta)?;
                let mid = f64::midpoint(lower, upper);
                let half = 0.5 * (upper - lower);
                normalize_and_map(&rule, |xi| mid + half * xi)
            }
            Self::FromDistribution(spec) => match spec {
                DistributionSpec::Normal { mean, std_dev } => {
                    Self::GaussHermite { mean, std_dev }.rule_1d_prob(k)
                }
                DistributionSpec::Uniform { lower, upper } => {
                    Self::GaussLegendre { lower, upper }.rule_1d_prob(k)
                }
                DistributionSpec::Exponential { rate } => Self::GaussLaguerre {
                    alpha: 0.0,
                    scale: 1.0 / rate,
                }
                .rule_1d_prob(k),
                DistributionSpec::Gamma { shape, scale } => Self::GaussLaguerre {
                    alpha: shape - 1.0,
                    scale,
                }
                .rule_1d_prob(k),
                DistributionSpec::Beta {
                    alpha,
                    beta,
                    lower,
                    upper,
                } => Self::GaussJacobi {
                    alpha: beta - 1.0,
                    beta: alpha - 1.0,
                    lower,
                    upper,
                }
                .rule_1d_prob(k),
            },
        }
    }

    /// Build 0-based level-`k` difference rule $\Delta_k = Q_k - Q_{k-1}$ ($\Delta_0 = Q_0$).
    fn delta_1d(self, k: usize) -> Result<Vec<(f64, f64)>, Error> {
        let cur = self.rule_1d_prob(k)?;

        if k == 0 {
            return Ok(cur);
        }

        let prev = self.rule_1d_prob(k - 1)?;
        let mut merged: BTreeMap<i64, (f64, f64)> = BTreeMap::new();

        for (x, w) in cur {
            let key = quantize_coord(x);
            merged.entry(key).and_modify(|e| e.1 += w).or_insert((x, w));
        }

        for (x, w) in prev {
            let key = quantize_coord(x);
            merged
                .entry(key)
                .and_modify(|e| e.1 -= w)
                .or_insert((x, -w));
        }

        Ok(merged
            .into_values()
            .filter(|&(_, w)| w.abs() > 1e-15)
            .collect())
    }
}

fn map_interval_prob(rule: &GaussianRule, lower: f64, upper: f64) -> Vec<(f64, f64)> {
    let mid = f64::midpoint(lower, upper);
    let half = 0.5 * (upper - lower);

    rule.nodes()
        .iter()
        .zip(rule.weights().iter())
        .map(|(&xi, &w)| (mid + half * xi, 0.5 * w))
        .collect()
}

fn normalize_and_map(
    rule: &GaussianRule,
    mut map_x: impl FnMut(f64) -> f64,
) -> Result<Vec<(f64, f64)>, Error> {
    let sum_w: f64 = rule.weights().iter().sum();

    if !sum_w.is_finite() || sum_w <= 0.0 {
        return Err(Error::Overflow);
    }

    let inv = 1.0 / sum_w;

    Ok(rule
        .nodes()
        .iter()
        .zip(rule.weights().iter())
        .map(|(&xi, &w)| (map_x(xi), w * inv))
        .collect())
}

#[inline]
fn quantize_coord(x: f64) -> i64 {
    let scaled = x * 1.0e12;

    if scaled >= 0.0 {
        (scaled + 0.5) as i64
    } else {
        (scaled - 0.5) as i64
    }
}

/// Deduplicated high-dimensional isotropic or anisotropic **Smolyak sparse grid**
/// ($1 \le D \le 200$, $1 \le \text{level} \le 12$).
///
/// Overlapping points across Smolyak $\Delta$-subgrids are automatically coalesced
/// into unique nodes with combined probability weights ($\sum w_k = 1$), so any
/// model callback is evaluated strictly once per unique point.
#[derive(Clone, Debug, PartialEq)]
pub struct SmolyakGrid {
    dim: usize,
    level: usize,
    nodes_flat: Vec<f64>,
    weights: Vec<f64>,
}

impl SmolyakGrid {
    /// Construct an isotropic Smolyak sparse grid at `level >= 1` using one
    /// [`SmolyakRule1d`] per input dimension (`1 <= rules.len() <= 200`).
    ///
    /// Admissible multi-indices satisfy $\sum_{j=0}^{D-1} k_j \le \text{level} - 1$.
    ///
    /// # Errors
    ///
    /// Rejects invalid dimension (`0` or `> 200`), invalid level (`0` or `> 12`),
    /// invalid 1D rule parameters (e.g. `GaussPatterson` with `level > 5`), or
    /// grids exceeding the internal node budget (`250_000` unique points).
    pub fn isotropic(rules: &[SmolyakRule1d], level: usize) -> Result<Self, Error> {
        let aniso = vec![1.0_f64; rules.len()];
        Self::anisotropic(rules, &aniso, level)
    }

    /// Construct an anisotropic Smolyak sparse grid at `level >= 1` with positive
    /// per-axis anisotropy weights `aniso_weights` (smaller weight permits finer
    /// refinement along that axis).
    ///
    /// Admissible multi-indices satisfy $\sum_{j=0}^{D-1} w_j k_j \le \text{level} - 1$.
    ///
    /// # Errors
    ///
    /// Rejects mismatched or non-positive/non-finite `aniso_weights`, invalid
    /// dimension or level, invalid 1D rules, or grids exceeding `250_000` unique nodes.
    pub fn anisotropic(
        rules: &[SmolyakRule1d],
        aniso_weights: &[f64],
        level: usize,
    ) -> Result<Self, Error> {
        let d = rules.len();

        if d == 0
            || d > SMOLYAK_GRID_MAX_DIM
            || aniso_weights.len() != d
            || level == 0
            || level > SMOLYAK_GRID_MAX_LEVEL
        {
            return Err(Error::InvalidDomain);
        }

        for &w in aniso_weights {
            if !w.is_finite() {
                return Err(Error::NonFinite);
            }

            if w <= 0.0 {
                return Err(Error::InvalidDomain);
            }
        }

        let budget = (level - 1) as f64;
        let mut centers = Vec::with_capacity(d);
        let mut center_keys = Vec::with_capacity(d);
        let mut deltas: Vec<Vec<Vec<(f64, f64)>>> = Vec::with_capacity(d);

        for j in 0..d {
            let max_k_f = ((budget / aniso_weights[j]) + 1e-12).floor();

            if !max_k_f.is_finite() || max_k_f < 0.0 || max_k_f > (SMOLYAK_GRID_MAX_LEVEL as f64) {
                return Err(Error::InvalidDomain);
            }

            let max_k = max_k_f as usize;
            let mut axis_deltas = Vec::with_capacity(max_k + 1);

            for k in 0..=max_k {
                axis_deltas.push(rules[j].delta_1d(k)?);
            }

            let center_x = axis_deltas[0][0].0;
            centers.push(center_x);
            center_keys.push(quantize_coord(center_x));
            deltas.push(axis_deltas);
        }

        let mut node_map: SmolyakNodeMap = BTreeMap::new();
        let mut active_levels: Vec<(usize, usize)> = Vec::new();
        let mut key_buf: Vec<(u16, i64)> = Vec::new();
        let mut coord_buf: Vec<(u16, f64)> = Vec::new();

        let mut ctx = DeltaBuildCtx {
            aniso_weights,
            center_keys: &center_keys,
            deltas: &deltas,
            node_map: &mut node_map,
            key_buf: &mut key_buf,
            coord_buf: &mut coord_buf,
        };

        enumerate_delta_indices(&mut ctx, 0, budget + 1e-12, &mut active_levels)?;

        let mut nodes_flat = Vec::new();
        let mut weights = Vec::new();

        for (_, (w, sparse_coords)) in node_map {
            if w.abs() <= 1e-15 {
                continue;
            }

            let row_start = nodes_flat.len();
            nodes_flat.extend_from_slice(&centers);

            for (axis, val) in sparse_coords {
                nodes_flat[row_start + usize::from(axis)] = val;
            }

            weights.push(w);
        }

        if weights.is_empty() {
            return Err(Error::InvalidDomain);
        }

        Ok(Self {
            dim: d,
            level,
            nodes_flat,
            weights,
        })
    }

    /// Construct an isotropic Golub–Welsch Smolyak sparse grid matching a slice
    /// of Wiener–Askey [`DistributionSpec`] input distributions.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::isotropic`].
    pub fn from_distributions(specs: &[DistributionSpec], level: usize) -> Result<Self, Error> {
        let rules: Vec<SmolyakRule1d> = specs
            .iter()
            .copied()
            .map(SmolyakRule1d::FromDistribution)
            .collect();
        Self::isotropic(&rules, level)
    }

    /// Construct an anisotropic Golub–Welsch Smolyak sparse grid matching a slice
    /// of Wiener–Askey [`DistributionSpec`] input distributions.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::anisotropic`].
    pub fn anisotropic_from_distributions(
        specs: &[DistributionSpec],
        aniso_weights: &[f64],
        level: usize,
    ) -> Result<Self, Error> {
        let rules: Vec<SmolyakRule1d> = specs
            .iter()
            .copied()
            .map(SmolyakRule1d::FromDistribution)
            .collect();
        Self::anisotropic(&rules, aniso_weights, level)
    }

    /// Input dimension $D$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Smolyak level $L \ge 1$.
    #[inline]
    #[must_use]
    pub const fn level(&self) -> usize {
        self.level
    }

    /// Number of unique coalesced sparse-grid quadrature nodes.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    /// Whether the grid contains zero nodes.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    /// Row-major flattened coordinates of all unique nodes (`len() * dim()`).
    #[inline]
    #[must_use]
    pub fn nodes_flat(&self) -> &[f64] {
        &self.nodes_flat
    }

    /// Combined probability weights for each unique node (`sum == 1.0`).
    #[inline]
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Borrow the `index`-th $D$-dimensional node slice.
    #[inline]
    #[must_use]
    pub fn node(&self, index: usize) -> Option<&[f64]> {
        if index >= self.weights.len() {
            return None;
        }

        let start = index * self.dim;
        Some(&self.nodes_flat[start..start + self.dim])
    }

    /// Evaluate the expectation $\sum_{k=0}^{Q-1} w_k f(\mathbf{x}_k)$ using
    /// compensated Neumaier summation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if `f` returns a non-finite value, or
    /// [`Error::Overflow`] if the accumulated sum overflows `f64`.
    pub fn integrate(&self, mut f: impl FnMut(&[f64]) -> f64) -> Result<f64, Error> {
        let mut sum = Neumaier::start::<f64>();

        for (k, &w) in self.weights.iter().enumerate() {
            let row = k * self.dim;
            let fx = f(&self.nodes_flat[row..row + self.dim]);

            if !fx.is_finite() {
                return Err(Error::NonFinite);
            }

            let term = w * fx;

            if !term.is_finite() {
                return Err(Error::Overflow);
            }

            Neumaier::add(&mut sum, term);
        }

        let total = Neumaier::total(sum);

        if total.is_finite() {
            Ok(total)
        } else {
            Err(Error::Overflow)
        }
    }

    /// Fallible expectation integration over all unique sparse-grid nodes.
    ///
    /// # Errors
    ///
    /// Propagates [`CallbackError::Evaluation`], or returns [`CallbackError::NonFinite`]
    /// if a sample or accumulated sum is non-finite.
    pub fn try_integrate<E>(
        &self,
        mut f: impl FnMut(&[f64]) -> Result<f64, E>,
    ) -> Result<f64, CallbackError<E>> {
        let mut sum = Neumaier::start::<f64>();

        for (k, &w) in self.weights.iter().enumerate() {
            let row = k * self.dim;
            let fx = f(&self.nodes_flat[row..row + self.dim]).map_err(CallbackError::Evaluation)?;

            if !fx.is_finite() {
                return Err(CallbackError::NonFinite);
            }

            let term = w * fx;

            if !term.is_finite() {
                return Err(CallbackError::NonFinite);
            }

            Neumaier::add(&mut sum, term);
        }

        let total = Neumaier::total(sum);

        if total.is_finite() {
            Ok(total)
        } else {
            Err(CallbackError::NonFinite)
        }
    }

    /// Evaluate `f` once per unique deduplicated sparse-grid node and project onto
    /// a [`SparsePce`] basis via [`SparsePce::fit_from_quadrature`].
    ///
    /// # Errors
    ///
    /// Propagates [`StatsError`] if `specs.len() != self.dim()`, any model evaluation
    /// is non-finite, or `truncation` / `specs` are invalid.
    pub fn fit_sparse_pce(
        &self,
        specs: &[DistributionSpec],
        truncation: &SparseTruncation,
        mut f: impl FnMut(&[f64]) -> f64,
    ) -> Result<SparsePce, StatsError> {
        if specs.len() != self.dim {
            return Err(StatsError::InvalidDimension {
                requested: specs.len(),
                max: self.dim,
            });
        }

        let mut y_values = Vec::with_capacity(self.weights.len());

        for k in 0..self.weights.len() {
            let row = k * self.dim;
            let y = f(&self.nodes_flat[row..row + self.dim]);

            if !y.is_finite() {
                return Err(StatsError::InvalidParameter);
            }

            y_values.push(y);
        }

        SparsePce::fit_from_quadrature(
            specs,
            truncation,
            &self.nodes_flat,
            &self.weights,
            &y_values,
        )
    }
}

type SmolyakNodeMap = BTreeMap<Vec<(u16, i64)>, (f64, Vec<(u16, f64)>)>;

struct DeltaBuildCtx<'a> {
    aniso_weights: &'a [f64],
    center_keys: &'a [i64],
    deltas: &'a [Vec<Vec<(f64, f64)>>],
    node_map: &'a mut SmolyakNodeMap,
    key_buf: &'a mut Vec<(u16, i64)>,
    coord_buf: &'a mut Vec<(u16, f64)>,
}

/// Enumerate all sparse admissible multi-indices `(axis, k_axis >= 1)` satisfying
/// `sum w_j k_j <= remaining_budget` without iterating over zero axes.
fn enumerate_delta_indices(
    ctx: &mut DeltaBuildCtx<'_>,
    start_axis: usize,
    remaining_budget: f64,
    active_levels: &mut Vec<(usize, usize)>,
) -> Result<(), Error> {
    // Emit the tensor product of the current active levels.
    accumulate_delta_tensor(ctx, active_levels, 0, 1.0)?;

    let d = ctx.aniso_weights.len();

    for axis in start_axis..d {
        let w_axis = ctx.aniso_weights[axis];

        if w_axis > remaining_budget {
            continue;
        }

        let max_k = ((remaining_budget / w_axis) + 1e-12)
            .floor()
            .min((ctx.deltas[axis].len() - 1) as f64) as usize;

        for k in 1..=max_k {
            let cost = w_axis * (k as f64);

            if cost > remaining_budget {
                break;
            }

            active_levels.push((axis, k));
            enumerate_delta_indices(ctx, axis + 1, remaining_budget - cost, active_levels)?;
            active_levels.pop();
        }
    }

    Ok(())
}

/// Accumulate the tensor product of 1D difference rules along `active_levels` into
/// the deduplicated sparse-key map.
fn accumulate_delta_tensor(
    ctx: &mut DeltaBuildCtx<'_>,
    active_levels: &[(usize, usize)],
    pos: usize,
    weight: f64,
) -> Result<(), Error> {
    if pos == active_levels.len() {
        if let Some(entry) = ctx.node_map.get_mut(ctx.key_buf.as_slice()) {
            entry.0 += weight;
        } else {
            if ctx.node_map.len() >= MAX_SMOLYAK_GRID_NODES {
                return Err(Error::InvalidDomain);
            }

            ctx.node_map
                .insert(ctx.key_buf.clone(), (weight, ctx.coord_buf.clone()));
        }

        return Ok(());
    }

    let (axis, k) = active_levels[pos];
    let delta_len = ctx.deltas[axis][k].len();
    let center_key = ctx.center_keys[axis];

    for idx in 0..delta_len {
        let (x, w) = ctx.deltas[axis][k][idx];
        let qx = quantize_coord(x);
        let pushed = qx != center_key;

        if pushed {
            ctx.key_buf.push((axis as u16, qx));
            ctx.coord_buf.push((axis as u16, x));
        }

        accumulate_delta_tensor(ctx, active_levels, pos + 1, weight * w)?;

        if pushed {
            ctx.key_buf.pop();
            ctx.coord_buf.pop();
        }
    }

    Ok(())
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gauss_patterson_rules_are_nested_positive_and_exact_up_to_degree_47() {
        let expected_counts = [1_usize, 3, 7, 15, 31];
        let exact_degrees = [1_usize, 5, 11, 23, 47];

        let mut rules = Vec::new();

        for level in 0..=GAUSS_PATTERSON_MAX_LEVEL {
            let rule = gauss_patterson_rule(level).unwrap();
            assert_eq!(rule.len(), expected_counts[level]);

            // All nodes strictly inside (-1, 1), sorted, symmetric, and weights positive summing to 2.
            let mut sum_w = 0.0_f64;

            for i in 0..rule.len() {
                let x = rule.nodes()[i];
                let w = rule.weights()[i];
                assert!(x > -1.0 && x < 1.0);
                assert!(w > 0.0);
                sum_w += w;

                if i > 0 {
                    assert!(rule.nodes()[i - 1] < x);
                }

                let m = rule.len() - 1 - i;
                assert!((x + rule.nodes()[m]).abs() < 1e-14);
                assert!((w - rule.weights()[m]).abs() < 1e-14);
            }

            assert!((sum_w - 2.0).abs() < 1e-14);

            // Verify exactness on every monomial x^d for d = 0..=exact_degrees[level].
            for d in 0..=exact_degrees[level] {
                let approx = rule.integrate(|x| x.powi(d as i32)).unwrap();
                let exact = if d % 2 == 1 {
                    0.0
                } else {
                    2.0 / ((d + 1) as f64)
                };

                assert!(
                    (approx - exact).abs() < 1e-13,
                    "GP level {level} degree {d}: got {approx}, expected {exact}"
                );
            }

            rules.push(rule);
        }

        // Verify strict nestedness: every node of level k appears in level k + 1.
        for level in 0..GAUSS_PATTERSON_MAX_LEVEL {
            for &x_prev in rules[level].nodes() {
                let found = rules[level + 1]
                    .nodes()
                    .iter()
                    .any(|&x_next| (x_next - x_prev).abs() < 1e-14);
                assert!(
                    found,
                    "GP level {level} node {x_prev} missing from level {}",
                    level + 1
                );
            }
        }
    }

    #[test]
    fn smolyak_grid_coalesces_duplicates_and_integrates_mixed_wiener_askey_distributions() {
        // Mixed 4D expectation: Normal(1, 0.5^2) x Uniform[-2, 4] x Gamma(3, 0.5) x Beta(2, 5, [0, 2]).
        let specs = [
            DistributionSpec::normal(1.0, 0.5),
            DistributionSpec::uniform(-2.0, 4.0),
            DistributionSpec::gamma(3.0, 0.5),
            DistributionSpec::beta(2.0, 5.0, 0.0, 2.0),
        ];

        let grid = SmolyakGrid::from_distributions(&specs, 3).unwrap();
        let weight_sum: f64 = grid.weights().iter().sum();
        assert!((weight_sum - 1.0).abs() < 1e-13);

        // Exact expectations:
        // E[X0] = 1, E[X0^2] = 1.25
        // E[X1] = 1, E[X1^2] = 1 + 36/12 = 4.0
        // E[X2] = 1.5, E[X2^2] = 3 * 4 * 0.25 = 3.0
        // E[X3] = 2 * (2 / 7) = 4/7, E[X3^2] = 4 * (2 * 3) / (7 * 8) = 3/7
        let approx = grid
            .integrate(|x| {
                0.5 + 1.2 * x[0] * x[1] - 0.7 * x[2] * x[3]
                    + 0.3 * x[0] * x[0]
                    + 0.2 * x[1] * x[1]
                    + 0.4 * x[2] * x[2]
                    + 0.9 * x[3] * x[3]
            })
            .unwrap();

        let exact = 0.5 + 1.2 * 1.0 * 1.0 - 0.7 * 1.5 * (4.0 / 7.0)
            + 0.3 * 1.25
            + 0.2 * 4.0
            + 0.4 * 3.0
            + 0.9 * (3.0 / 7.0);

        assert!(
            (approx - exact).abs() < 1e-12,
            "mixed Smolyak: got {approx}, expected {exact}"
        );

        // Also test Gauss-Patterson & Clenshaw-Curtis nested grids in 4D with duplicate coalescing.
        let gp_rules = [SmolyakRule1d::gauss_patterson(0.0, 1.0); 4];
        let gp_grid = SmolyakGrid::isotropic(&gp_rules, 4).unwrap();
        let cc_rules = [SmolyakRule1d::clenshaw_curtis(0.0, 1.0); 4];
        let cc_grid = SmolyakGrid::isotropic(&cc_rules, 4).unwrap();

        // Product of smooth polynomials: E[x0^4 x1^2 + cos(x2) exp(x3)] on [0, 1]^4.
        let f_smooth = |x: &[f64]| x[0].powi(4) * x[1].powi(2) + x[2].cos() * x[3].exp();
        let exact_smooth = (1.0 / 5.0) * (1.0 / 3.0) + 1.0_f64.sin() * (1.0_f64.exp() - 1.0);

        let gp_val = gp_grid.integrate(f_smooth).unwrap();
        let cc_val = cc_grid.integrate(f_smooth).unwrap();
        let cc_grid_l5 = SmolyakGrid::isotropic(&cc_rules, 5).unwrap();
        let cc_val_l5 = cc_grid_l5.integrate(f_smooth).unwrap();

        assert!(
            (gp_val - exact_smooth).abs() < 1e-10,
            "GP 4D Smolyak level 4: got {gp_val}, expected {exact_smooth}"
        );
        assert!(
            (cc_val - exact_smooth).abs() < 1e-6,
            "CC 4D Smolyak level 4: got {cc_val}, expected {exact_smooth}"
        );
        assert!(
            (cc_val_l5 - exact_smooth).abs() < 1e-10,
            "CC 4D Smolyak level 5: got {cc_val_l5}, expected {exact_smooth}"
        );

        // Gauss-Patterson level 4 in 4D uses far fewer nodes than tensor product 15^4 = 50,625!
        assert!(gp_grid.len() < 1_000);
    }

    #[test]
    fn smolyak_grid_scales_cleanly_to_100d_isotropic_and_200d_anisotropic() {
        // 100D isotropic level-2 Gauss-Patterson grid: exact 1 + 2 * 100 = 201 unique points!
        let rules_100 = vec![SmolyakRule1d::gauss_patterson(-1.0, 1.0); 100];
        let grid_100 = SmolyakGrid::isotropic(&rules_100, 2).unwrap();
        assert_eq!(grid_100.len(), 201);

        let sum_x4 = grid_100
            .integrate(|x| x.iter().map(|&v| v.powi(4)).sum::<f64>())
            .unwrap();
        let exact_100 = 100.0 / 5.0; // E[X^4] = 1/5 on U[-1, 1]
        assert!(
            (sum_x4 - exact_100).abs() < 1e-12,
            "100D GP level-2: {sum_x4} vs {exact_100}"
        );

        // 200D anisotropic Smolyak grid: 4 active dimensions (weight 1.0) + 196 weak dimensions (weight 3.0)
        // at level 4 (budget 3.0) => high accuracy on the 4 active axes + linear/quadratic on all 200 axes!
        let rules_200 = vec![SmolyakRule1d::gauss_hermite(0.0, 1.0); 200];
        let mut weights_200 = vec![3.0_f64; 200];

        for w in &mut weights_200[..4] {
            *w = 1.0;
        }

        let grid_200 = SmolyakGrid::anisotropic(&rules_200, &weights_200, 4).unwrap();
        assert!(
            grid_200.len() < 1_000,
            "200D anisotropic Smolyak should stay compact, got {} nodes",
            grid_200.len()
        );

        // Exact N(0, 1) expectation of z0^2 z1^2 z2^2 + z3^4 + sum_{k=4..200} 0.01 z_k^2:
        // E[z0^2 z1^2 z2^2] = 1, E[z3^4] = 3, E[sum 0.01 z_k^2] = 1.96 -> total = 5.96.
        let approx_200 = grid_200
            .integrate(|z| {
                let active = z[0] * z[0] * z[1] * z[1] * z[2] * z[2] + z[3].powi(4);
                let weak: f64 = z[4..].iter().map(|&v| 0.01 * v * v).sum();
                active + weak
            })
            .unwrap();

        assert!(
            (approx_200 - 5.96).abs() < 1e-11,
            "200D anisotropic Smolyak: got {approx_200}, expected 5.96"
        );
    }

    #[test]
    fn smolyak_grid_bridges_directly_into_sparse_pce_projection() {
        let specs = [
            DistributionSpec::standard_normal(),
            DistributionSpec::uniform(-1.0, 1.0),
            DistributionSpec::exponential(2.0),
        ];

        // Level 4 Golub-Welsch Smolyak grid integrates polynomial degree up to 7 exactly!
        let grid = SmolyakGrid::from_distributions(&specs, 4).unwrap();
        let trunc = SparseTruncation::TotalDegree(2);

        let pce = grid
            .fit_sparse_pce(&specs, &trunc, |x| {
                2.0 + 1.5 * x[0] - 0.8 * x[1] + 0.6 * x[2] + 0.4 * x[0] * x[1]
            })
            .unwrap();

        // Exact: E[X0]=0, Var(X0)=1; E[X1]=0, Var(X1)=1/3; E[X2]=0.5, Var(X2)=0.25.
        let exact_mean = 2.0 + 0.6 * 0.5;
        let exact_var = 1.5 * 1.5 + 0.8 * 0.8 / 3.0 + 0.6 * 0.6 * 0.25 + 0.4 * 0.4 / 3.0;
        let sobol = pce.sobol_indices();

        assert!((pce.mean() - exact_mean).abs() < 1e-12);
        assert!((pce.variance() - exact_var).abs() < 1e-12);
        assert!((sobol.first_order[0] - (1.5 * 1.5 / exact_var)).abs() < 1e-12);
        assert!((sobol.total_order[0] - ((1.5 * 1.5 + 0.4 * 0.4 / 3.0) / exact_var)).abs() < 1e-12);
    }
}

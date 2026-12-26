use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::poly::chebyshev_eval_on;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use crate::Error;

use super::fun1d::ChebFun1D;
use super::fun2d::{ChebFun2D, values_2d_to_cheb_coeffs};
use super::linalg::{
    chebyshev_diff_matrix, chop_cheb_tail, is_cheb_resolved, lobatto_unit_node, map_unit_to_domain,
    mat_mul_sq, real_schur_decomposition, solve_linear_system, solve_schur_sylvester,
    validate_interval, values_to_cheb_coeffs,
};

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

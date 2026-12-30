//! Integration tests for BS32 quadrature: Filon–Clenshaw–Curtis and Levin
//! collocation oscillatory quadrature at omega = 10^4 in O(1) nodes, plus
//! Golub–Welsch arbitrary-order Gauss–Hermite, Gauss–Laguerre, and Gauss–Jacobi.

use broomstick_core::special::{lgamma, tgamma};
use broomstick_quadrature::{
    filon_clenshaw_curtis, filon_clenshaw_curtis_cos, filon_clenshaw_curtis_sin,
    gauss_hermite_probabilist_rule, gauss_hermite_rule, gauss_jacobi_rule, gauss_laguerre_rule,
    gauss_legendre_rule, levin_collocation, levin_collocation_complex,
};

#[test]
fn filon_clenshaw_curtis_omega_1e4_o1_nodes_below_1e_12() {
    // ∫_0^2 (1 / (1 + x^2)) * exp(i * w * x) dx vs analytic polynomial/exponential tests
    // and ∫_a^b (x^3 * exp(-x)) * exp(i * w * x) dx via exact antiderivative!
    // Exact antiderivative of exp(c * x) * P(x) where c = -1 + i * w:
    // Use f(x) = exp(-0.5 * x) * cos(x) = 0.5 * (exp((-0.5+i)x) + exp((-0.5-i)x))!
    // Exact integral of exp(alpha * x) over [a, b] for complex alpha = ar + i*ai is
    // (exp(alpha * b) - exp(alpha * a)) / alpha.
    let exact_exp_complex = |ar: f64, ai: f64, a: f64, b: f64| -> (f64, f64) {
        let (sb, cb) = (ai * b).sin_cos();
        let (sa, ca) = (ai * a).sin_cos();
        let eb = (ar * b).exp();
        let ea = (ar * a).exp();
        let nr = eb * cb - ea * ca;
        let ni = eb * sb - ea * sa;
        let d = ar * ar + ai * ai;
        ((nr * ar + ni * ai) / d, (ni * ar - nr * ai) / d)
    };

    let (a, b) = (-0.5_f64, 1.75_f64);
    let f = |x: f64| (-0.5 * x).exp() * x.cos();

    for &omega in &[0.0_f64, 1e-4, 3.5, 42.0, 1e3, 1e4, 1e5] {
        let mut evals = 0_usize;
        let (re, im) = filon_clenshaw_curtis(
            |x| {
                evals += 1;
                f(x)
            },
            a,
            b,
            omega,
            24,
        )
        .unwrap();

        // Strictly O(1) evaluations (25 nodes) independent of omega!
        assert_eq!(evals, 25);

        let (r1, i1) = exact_exp_complex(-0.5, omega + 1.0, a, b);
        let (r2, i2) = exact_exp_complex(-0.5, omega - 1.0, a, b);
        let exact_r = f64::midpoint(r1, r2);
        let exact_i = f64::midpoint(i1, i2);

        assert!(
            (re - exact_r).abs() < 1e-12 && (im - exact_i).abs() < 1e-12,
            "omega={omega}: got ({re}, {im}) vs exact ({exact_r}, {exact_i})"
        );

        let c_only = filon_clenshaw_curtis_cos(f, a, b, omega, 24).unwrap();
        let s_only = filon_clenshaw_curtis_sin(f, a, b, omega, 24).unwrap();
        assert!((c_only - exact_r).abs() < 1e-12);
        assert!((s_only - exact_i).abs() < 1e-12);
    }
}

#[test]
fn levin_collocation_nonlinear_phase_omega_1e4_below_1e_12() {
    // 1. Nonlinear phase g(x) = exp(x), g'(x) = exp(x) on [0, 1], omega = 10^4:
    //    ∫_0^1 exp(x) * exp(i * w * exp(x)) dx = (exp(i * w * e) - exp(i * w)) / (i * w)!
    let omega = 1e4_f64;
    let mut evals = 0_usize;
    let (re, im) = levin_collocation(
        |x| {
            evals += 1;
            x.exp()
        },
        f64::exp,
        f64::exp,
        0.0,
        1.0,
        omega,
        24,
    )
    .unwrap();

    assert_eq!(evals, 25);

    let e1 = 1.0_f64.exp();
    let (se, ce) = (omega * e1).sin_cos();
    let (s0, c0) = omega.sin_cos();
    // ( (ce - c0) + i*(se - s0) ) / (i * omega) = ((se - s0) - i*(ce - c0)) / omega
    let exact_r = (se - s0) / omega;
    let exact_i = -(ce - c0) / omega;

    assert!(
        (re - exact_r).abs() < 1e-12 && (im - exact_i).abs() < 1e-12,
        "Levin exp-phase mismatch: got ({re}, {im}) vs ({exact_r}, {exact_i})"
    );

    // 2. General smooth amplitude + cubic-linear phase g(x) = x + 0.3 * x^3, omega = 10^4.
    let g = |x: f64| x + 0.3 * x * x * x;
    let gp = |x: f64| 1.0 + 0.9 * x * x;
    let p = |x: f64| (-0.4 * x).exp() * (1.0 + 0.5 * x * x);
    let pp = |x: f64| (-0.4 * x).exp() * (-0.4 + x - 0.2 * x * x);

    let (cr, ci) = levin_collocation_complex(
        |x| (pp(x), omega * gp(x) * p(x)),
        g,
        gp,
        0.2,
        1.3,
        omega,
        24,
    )
    .unwrap();

    let (sb, cb) = (omega * g(1.3)).sin_cos();
    let (sa, ca) = (omega * g(0.2)).sin_cos();
    let exact_cr = p(1.3) * cb - p(0.2) * ca;
    let exact_ci = p(1.3) * sb - p(0.2) * sa;

    assert!((cr - exact_cr).abs() < 1e-12 && (ci - exact_ci).abs() < 1e-12);
}

#[test]
fn golub_welsch_arbitrary_order_hermite_laguerre_jacobi_legendre_exactness() {
    // Verify degree 2n - 1 exactness (<= 1e-13 relative error) at higher orders (n = 20).
    let n = 20_usize;

    // 1. Gauss-Legendre n = 20 (exact up to deg 39).
    let gl = gauss_legendre_rule(n).unwrap();
    for deg in 0..(2 * n) {
        let got = gl.integrate(|x| x.powi(deg as i32)).unwrap();
        let exact = if deg % 2 == 1 {
            0.0
        } else {
            2.0 / ((deg + 1) as f64)
        };
        assert!(
            (got - exact).abs() <= 1e-13 * exact.abs().max(1.0),
            "Legendre deg={deg}: {got} vs {exact}"
        );
    }

    // 2. Gauss-Hermite probabilist n = 16 (standard normal moments E[Z^{2k}] = (2k - 1)!!).
    let ghp = gauss_hermite_probabilist_rule(16).unwrap();
    let mut double_fact = 1.0_f64;

    for deg in 0..32_usize {
        let got = ghp.integrate(|z| z.powi(deg as i32)).unwrap();
        let exact = if deg % 2 == 1 {
            0.0
        } else {
            if deg > 0 {
                double_fact *= (deg - 1) as f64;
            }
            double_fact
        };
        assert!(
            (got - exact).abs() <= 1e-13 * exact.abs().max(1.0),
            "Probabilist Hermite deg={deg}: {got} vs {exact}"
        );
    }

    // 3. Physicist Gauss-Hermite n = 18.
    let gh = gauss_hermite_rule(18).unwrap();
    for deg in 0..36_usize {
        let got = gh.integrate(|x| x.powi(deg as i32)).unwrap();
        let exact = if deg % 2 == 1 {
            0.0
        } else {
            tgamma(0.5 * (deg as f64) + 0.5)
        };
        assert!(
            (got - exact).abs() <= 1e-13 * exact.abs().max(1.0),
            "Physicist Hermite deg={deg}: {got} vs {exact}"
        );
    }

    // 4. Generalized Gauss-Laguerre n = 16, alpha = 1.5.
    let alpha_lag = 1.5_f64;
    let glag = gauss_laguerre_rule(16, alpha_lag).unwrap();
    for deg in 0..32_usize {
        let got = glag.integrate(|x| x.powi(deg as i32)).unwrap();
        let exact = lgamma((deg as f64) + alpha_lag + 1.0).exp();
        assert!(
            (got - exact).abs() <= 1e-13 * exact.abs().max(1.0),
            "Laguerre deg={deg}: {got} vs {exact}"
        );
    }

    // 5. Gauss-Jacobi n = 18, alpha = 1.25, beta = 2.5.
    let (a, b) = (1.25_f64, 2.5_f64);
    let gj = gauss_jacobi_rule(18, a, b).unwrap();
    for deg in 0..36_usize {
        let got = gj.integrate(|x| (1.0 - x).powi(deg as i32)).unwrap();
        let a_eff = a + (deg as f64);
        let exact =
            ((a_eff + b + 1.0) * core::f64::consts::LN_2 + lgamma(a_eff + 1.0) + lgamma(b + 1.0)
                - lgamma(a_eff + b + 2.0))
            .exp();
        assert!(
            (got - exact).abs() <= 1e-13 * exact.abs().max(1.0),
            "Jacobi deg={deg}: {got} vs {exact}"
        );
    }
}

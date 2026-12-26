use core::f64::consts::PI;

use super::*;

#[test]
fn chebfun1d_adaptive_calculus_and_colleague_global_roots() {
    // Oscillatory function f(x) = sin(12 x) + 0.3 cos(5 x) on [-1, 1].
    let f = ChebFun1D::from_fn(-1.0, 1.0, 1e-14, |x| {
        (12.0 * x).sin() + 0.3 * (5.0 * x).cos()
    })
    .unwrap();
    let g = ChebFun1D::from_fn(-1.0, 1.0, 1e-14, |x| (0.7 * x).exp()).unwrap();

    // Pointwise evaluation, derivative, integral, antiderivative, and product accuracy < 1e-13.
    let df = f.diff();
    let fg = f.mul(&g).unwrap();
    let int_f = f.integrate();
    let exact_int = 2.0 * 0.3 * (5.0_f64.sin() / 5.0);

    assert!((int_f - exact_int).abs() < 1e-14);

    let antideriv = f.cumsum();
    assert!(antideriv.eval(-1.0).unwrap().abs() < 1e-14);
    assert!((antideriv.eval(1.0).unwrap() - exact_int).abs() < 1e-14);

    for &x in &[-0.87_f64, -0.31, 0.14, 0.62, 0.95] {
        let exact_f = (12.0 * x).sin() + 0.3 * (5.0 * x).cos();
        let exact_df = 12.0 * (12.0 * x).cos() - 1.5 * (5.0 * x).sin();
        let exact_fg = exact_f * (0.7 * x).exp();

        assert!((f.eval(x).unwrap() - exact_f).abs() < 1e-13);
        assert!((df.eval(x).unwrap() - exact_df).abs() < 1e-12);
        assert!((fg.eval(x).unwrap() - exact_fg).abs() < 1e-13);
    }

    // Global colleague-matrix rootfinding on sin(25 x) over [-1, 1] (high-degree with subdivision!):
    // Exact roots are k * pi / 25 for k = -7..=7 -> 15 roots!
    let osc = ChebFun1D::from_fn(-1.0, 1.0, 1e-14, |x| (25.0 * x).sin()).unwrap();
    let roots = osc.roots().unwrap();

    assert_eq!(roots.len(), 15, "roots = {roots:?}");

    for (idx, &r) in roots.iter().enumerate() {
        let k = (idx as i32) - 7;
        let exact_r = (k as f64) * PI / 25.0;

        assert!(
            (r - exact_r).abs() < 1e-13,
            "root {idx}: got {r}, expected {exact_r}"
        );
    }
}

#[test]
fn chebfun1d_solves_linear_and_nonlinear_bvps_to_1e_13() {
    // 1. Linear variable-coefficient Robin BVP on [0, 1]:
    //    u''(x) + x u'(x) - 2 u(x) = f(x) with exact u(x) = exp(x) * sin(2 x).
    let u_exact = |x: f64| x.exp() * (2.0 * x).sin();
    let du_exact = |x: f64| x.exp() * ((2.0 * x).sin() + 2.0 * (2.0 * x).cos());
    let d2u_exact = |x: f64| x.exp() * (-3.0 * (2.0 * x).sin() + 4.0 * (2.0 * x).cos());

    let bc_l = RobinBc::robin(1.0, 0.5, u_exact(0.0) + 0.5 * du_exact(0.0));
    let bc_r = RobinBc::dirichlet(u_exact(1.0));

    let sol_lin = solve_bvp_1d(
        0.0,
        1.0,
        bc_l,
        bc_r,
        1e-14,
        |_| 1.0,
        |x| x,
        |_| -2.0,
        |x| d2u_exact(x) + x * du_exact(x) - 2.0 * u_exact(x),
    )
    .unwrap();

    for i in 0..=20 {
        let x = (i as f64) / 20.0;
        let err = (sol_lin.eval(x).unwrap() - u_exact(x)).abs();
        assert!(err < 1e-13, "linear BVP error at x={x}: {err:.3e}");
    }

    // 2. Nonlinear Bratu / exponential BVP on [0, 1]:
    //    u'' = exp(u) - f(x) with exact manufactured solution u(x) = cos(pi x / 2) + 0.25 x^2.
    let un_exact = |x: f64| (0.5 * PI * x).cos() + 0.25 * x * x;
    let d2un_exact = |x: f64| -0.25 * PI * PI * (0.5 * PI * x).cos() + 0.5;

    let sol_nl = solve_nonlinear_bvp_1d(
        0.0,
        1.0,
        RobinBc::dirichlet(un_exact(0.0)),
        RobinBc::dirichlet(un_exact(1.0)),
        1e-13,
        25,
        |x| 1.0 - 0.75 * x,
        |x, u, _du| {
            let g = u.exp() + (d2un_exact(x) - un_exact(x).exp());
            (g, u.exp(), 0.0)
        },
    )
    .unwrap();

    for i in 0..=20 {
        let x = (i as f64) / 20.0;
        let err = (sol_nl.eval(x).unwrap() - un_exact(x)).abs();
        assert!(err < 1e-13, "nonlinear BVP error at x={x}: {err:.3e}");
    }
}

#[test]
fn chebfun2d_calculus_and_helmholtz_bvp_to_1e_13() {
    // 1. Adaptive 2D surface calculus on [-1, 1] x [0, 2].
    let f2 = ChebFun2D::from_fn((-1.0, 1.0), (0.0, 2.0), 1e-14, |x, y| {
        (1.3 * x).sin() * (0.8 * y).cos() + 0.5 * x * x * y
    })
    .unwrap();

    let fx = f2.diff_x();
    let fy = f2.diff_y();
    let lap = f2.laplacian();

    let int_2d = f2.integrate_2d();
    // Integral of sin(1.3 x) on [-1, 1] is 0; integral of 0.5 x^2 y on [-1, 1] x [0, 2] = 0.5 * (2/3) * 2 = 2/3.
    assert!((int_2d - 2.0 / 3.0).abs() < 1e-13);

    let (qx, qy) = (0.37_f64, 1.23_f64);
    let exact_fx = 1.3 * (1.3 * qx).cos() * (0.8 * qy).cos() + qx * qy;
    let exact_fy = -0.8 * (1.3 * qx).sin() * (0.8 * qy).sin() + 0.5 * qx * qx;
    let exact_lap = (-1.69 - 0.64) * (1.3 * qx).sin() * (0.8 * qy).cos() + qy;

    assert!((fx.eval(qx, qy).unwrap() - exact_fx).abs() < 1e-12);
    assert!((fy.eval(qx, qy).unwrap() - exact_fy).abs() < 1e-12);
    assert!((lap.eval(qx, qy).unwrap() - exact_lap).abs() < 1e-11);

    // 2. 2D Dirichlet Helmholtz PDE: u_xx + u_yy + 2.5 u = f on [0, 1] x [-1, 1]
    //    Exact u(x, y) = exp(0.6 x) * sin(1.5 y) + 0.4 x^2 y.
    let lambda = 2.5_f64;
    let u_exact = |x: f64, y: f64| (0.6 * x).exp() * (1.5 * y).sin() + 0.4 * x * x * y;
    let lap_u = |x: f64, y: f64| (0.36 - 2.25) * (0.6 * x).exp() * (1.5 * y).sin() + 0.8 * y;

    let sol = solve_bvp_2d(
        (0.0, 1.0),
        (-1.0, 1.0),
        lambda,
        1e-13,
        |x, y| lap_u(x, y) + lambda * u_exact(x, y),
        u_exact,
    )
    .unwrap();

    for ix in 0..=8 {
        for jy in 0..=8 {
            let x = (ix as f64) / 8.0;
            let y = -1.0 + 2.0 * (jy as f64) / 8.0;
            let err = (sol.eval(x, y).unwrap() - u_exact(x, y)).abs();
            assert!(err < 1e-13, "2D BVP error at ({x}, {y}): {err:.3e}");
        }
    }
}

#[test]
fn chebfun_small_smoke_miri() {
    let f = ChebFun1D::from_fn(-1.0, 1.0, 1e-12, |x| x * x - 0.25).unwrap();
    let roots = f.roots().unwrap();

    assert_eq!(roots.len(), 2);
    assert!((roots[0] + 0.5).abs() < 1e-12);
    assert!((roots[1] - 0.5).abs() < 1e-12);
    assert!((f.integrate() - (2.0 / 3.0 - 0.5)).abs() < 1e-13);
}

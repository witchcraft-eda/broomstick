//! Cross-crate differential verification tests exercising mathematical
//! invariants at the seams between Broomstick modules.

use broomstick::complex::Complex;
use broomstick::core::{Elementary, smooth};
use broomstick::differentiation::{
    Dual, HyperDual, Jet, ReverseTape, TapeNode, Taylor, central, complex_step, derivative,
    gradient, gradient_into, hessian_forward, hessian_forward_into, jacobian, jacobian_forward,
    jacobian_forward_into, optimal_step_central, richardson, second_derivative, taylor_derivatives,
};
use broomstick::interpolation::{
    AaaApproximant, AaaOptions, Axis, BSplineCurve, BSplineSurface, BicubicGrid, Boundary,
    ChebyshevCurve, Curve, GaussianProcess, GpKernel, Interpolation, MonotoneBicubicGrid,
    MonotoneTricubicGrid, NurbsCurve, RbfInterpolator, RbfKernel, SparseChebyshevGrid,
    SplineBoundary,
};
use broomstick::interval::Interval;
use broomstick::quadrature::{
    AdaptiveOptions, clenshaw_curtis, gauss_kronrod, gauss_legendre_15, genz_malik,
    integrate_curve, integrate_infinite, integrate_semi_infinite_lower,
    integrate_semi_infinite_upper, qmc_integrate, smolyak_clenshaw_curtis,
};
use broomstick::roots::{
    AndersonAccelerator, AndersonOptions, BroydenOptions, DampedNewtonOptions, broyden_solve,
    damped_newton_solve, halley, newton, toms748,
};
use broomstick::views::{MatrixView, MatrixViewMut};

#[test]
fn curve_analytic_slopes_agree_with_finite_differences_across_all_modes() {
    let knots = [-2.0_f64, -0.75, 0.1, 1.25, 2.5, 4.0];
    let values: Vec<f64> = knots
        .iter()
        .map(|&x| (0.7 * x).sin() + 0.15 * x * x)
        .collect();

    let modes = [
        Interpolation::Linear,
        Interpolation::MonotoneCubic,
        Interpolation::Makima,
        Interpolation::CubicSpline(SplineBoundary::Natural),
        Interpolation::CubicSpline(SplineBoundary::NotAKnot),
        Interpolation::CubicSpline(SplineBoundary::Clamped(0.5, -0.25)),
    ];

    for kind in modes {
        let curve = Curve::from_slices(&knots, &values, Boundary::Reject, kind).unwrap();

        // Sample interior points well away from knots so linear/PCHIP derivatives are smooth.
        for seg in knots.windows(2) {
            for frac in [0.2, 0.5, 0.8] {
                let x = seg[0] + frac * (seg[1] - seg[0]);
                let (_, slope) = curve.sample_with_slope(x).unwrap();
                let h = optimal_step_central(x, 1.0).min(0.05 * (seg[1] - seg[0]));
                let fd = central(|t| curve.sample(t).unwrap(), x, h).unwrap();

                assert!(
                    (slope - fd).abs() <= 1e-7 * slope.abs().max(1.0),
                    "kind={kind:?}, x={x}: slope={slope}, fd={fd}"
                );
            }
        }
    }
}

#[test]
fn bicubic_grid_gradients_agree_with_finite_difference_jacobian() {
    let xs = [-1.5_f64, -0.4, 0.6, 1.7, 2.8];
    let ys = [-2.0_f64, -0.5, 0.75, 1.9, 3.1];
    let mut vals = Vec::with_capacity(xs.len() * ys.len());

    for &x in &xs {
        for &y in &ys {
            vals.push((0.6 * x).sin() * (0.5 * y).cos() + 0.2 * x * y);
        }
    }

    let pchip = BicubicGrid::new(
        [
            Axis::new(xs.to_vec(), Boundary::Clamp),
            Axis::new(ys.to_vec(), Boundary::Clamp),
        ],
        vals.clone(),
    )
    .unwrap();
    let spline = BicubicGrid::with_spline(
        [
            Axis::new(xs.to_vec(), Boundary::Clamp),
            Axis::new(ys.to_vec(), Boundary::Clamp),
        ],
        vals,
        SplineBoundary::NotAKnot,
    )
    .unwrap();

    for grid in [&pchip, &spline] {
        for pt in [[-0.9, -1.1], [0.1, 0.2], [1.2, 1.4], [2.1, 2.4]] {
            let (_, grad) = grid.sample_with_gradient(pt).unwrap();
            let j_fd = jacobian(|p: [f64; 2]| [grid.sample(p).unwrap()], pt, [1e-6, 1e-6]).unwrap();

            for axis in 0..2 {
                assert!(
                    (grad[axis] - j_fd[0][axis]).abs() <= 1e-7 * grad[axis].abs().max(1.0),
                    "pt={pt:?}, axis={axis}: grad={}, fd={}",
                    grad[axis],
                    j_fd[0][axis]
                );
            }
        }
    }
}

#[test]
fn integrate_curve_matches_adaptive_gauss_kronrod_across_interpolation_modes() {
    let knots = [-1.0_f64, -0.2, 0.5, 1.4, 2.7, 3.5];
    let values = [0.5_f64, 1.8, -0.4, 2.1, 0.7, -1.2];
    let opts = AdaptiveOptions::default()
        .with_abs_tol(1e-12)
        .with_rel_tol(1e-12);

    let modes = [
        Interpolation::Linear,
        Interpolation::MonotoneCubic,
        Interpolation::Makima,
        Interpolation::CubicSpline(SplineBoundary::Natural),
        Interpolation::CubicSpline(SplineBoundary::NotAKnot),
        Interpolation::CubicSpline(SplineBoundary::Clamped(-1.0, 2.0)),
    ];

    for kind in modes {
        let curve = Curve::from_slices(&knots, &values, Boundary::Reject, kind).unwrap();
        let exact = integrate_curve(&curve).unwrap();

        // Integrate piecewise per knot segment with GK15 so derivative kinks at knots
        // do not limit convergence of Gauss-Kronrod.
        let mut numeric = 0.0;

        for seg in knots.windows(2) {
            let rep = opts
                .gauss_kronrod(seg[0], seg[1], |x| curve.sample(x).unwrap())
                .unwrap();

            assert!(rep.converged, "kind={kind:?}, seg={seg:?}");
            numeric += rep.value;
        }

        assert!(
            (exact - numeric).abs() <= 1e-11 * exact.abs().max(1.0),
            "kind={kind:?}: integrate_curve={exact}, gk15={numeric}"
        );
    }

    // Periodic C^2 spline integrated over one full period.
    let p_knots: Vec<f64> = (0..=8)
        .map(|i| core::f64::consts::TAU * f64::from(i) / 8.0)
        .collect();
    let mut p_vals: Vec<f64> = p_knots
        .iter()
        .map(|&x| (2.0 * x).cos() + 0.5 * x.sin() + 1.0)
        .collect();
    *p_vals.last_mut().unwrap() = p_vals[0];

    let periodic = Curve::new(
        Axis::new(p_knots.clone(), Boundary::Periodic),
        p_vals,
        Interpolation::CubicSpline(SplineBoundary::Natural),
    )
    .unwrap();

    let exact_p = integrate_curve(&periodic).unwrap();
    let gk_p = gauss_kronrod(0.0, core::f64::consts::TAU, |x| periodic.sample(x).unwrap()).unwrap();

    assert!(gk_p.converged);
    assert!((exact_p - gk_p.value).abs() <= 1e-9);
}

#[test]
fn curve_crossings_agree_with_toms748_and_miss_no_sign_changes() {
    let knots: Vec<f64> = (0..=12).map(|i| f64::from(i) * 0.6).collect();
    let values: Vec<f64> = knots
        .iter()
        .map(|&x| (1.4 * x).sin() + 0.25 * (0.5 * x).cos())
        .collect();

    for kind in [
        Interpolation::Linear,
        Interpolation::MonotoneCubic,
        Interpolation::CubicSpline(SplineBoundary::NotAKnot),
    ] {
        let curve = Curve::from_slices(&knots, &values, Boundary::Reject, kind).unwrap();

        for target in [-0.7, -0.1, 0.0, 0.35, 0.8] {
            let crossings = curve.crossings(target);

            // Strictly increasing and tiny residuals.
            for w in crossings.windows(2) {
                assert!(
                    w[0] < w[1],
                    "duplicate or unsorted crossings: {crossings:?}"
                );
            }

            for &r in &crossings {
                let err = (curve.sample(r).unwrap() - target).abs();

                assert!(
                    err <= 1e-11,
                    "kind={kind:?}, target={target}, root={r}: residual={err:e}"
                );
            }

            // Dense sign-change scan: every sign change must match a reported crossing
            // and agree with TOMS 748 to near machine precision.
            let (lo, hi) = curve.domain();
            let steps = 400usize;

            for i in 0..steps {
                let x0 = lo + (hi - lo) * (i as f64 / steps as f64);
                let x1 = lo + (hi - lo) * ((i + 1) as f64 / steps as f64);
                let f0 = curve.sample(x0).unwrap() - target;
                let f1 = curve.sample(x1).unwrap() - target;

                if (f0 < 0.0 && f1 > 0.0) || (f0 > 0.0 && f1 < 0.0) {
                    let root = toms748(x0, x1, |x| curve.sample(x).unwrap() - target)
                        .unwrap()
                        .root;
                    let closest = crossings
                        .iter()
                        .map(|&c| (c - root).abs())
                        .fold(f64::INFINITY, f64::min);

                    assert!(
                        closest <= 1e-10,
                        "kind={kind:?}, target={target}: TOMS 748 root {root} missed by crossings {crossings:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn ad_powered_safeguarded_newton_matches_toms748() {
    fn f1<T: Elementary + From<f64> + Copy>(x: T) -> T {
        x.exp() - T::from(3.0) * x - T::from(1.0)
    }

    fn f2<T: Elementary + From<f64> + Copy>(x: T) -> T {
        x.cos() - x * x + T::from(0.5)
    }

    fn f3<T: Elementary + From<f64> + Copy>(x: T) -> T {
        (x * x + T::from(1.0)).ln() - T::from(0.8) * x.sin() - T::from(0.6)
    }

    let r1_n = newton(0.5_f64, 3.0, 1.5, |x| derivative(f1::<Dual<f64>>, x)).unwrap();
    let r1_t = toms748(0.5_f64, 3.0, f1::<f64>).unwrap();
    assert!((r1_n.root - r1_t.root).abs() <= 4.0 * f64::EPSILON);

    let r2_n = newton(0.0_f64, 2.0, 1.0, |x| derivative(f2::<Dual<f64>>, x)).unwrap();
    let r2_t = toms748(0.0_f64, 2.0, f2::<f64>).unwrap();
    assert!((r2_n.root - r2_t.root).abs() <= 4.0 * f64::EPSILON);

    let r3_n = newton(0.0_f64, 3.0, 1.2, |x| derivative(f3::<Dual<f64>>, x)).unwrap();
    let r3_t = toms748(0.0_f64, 3.0, f3::<f64>).unwrap();
    assert!((r3_n.root - r3_t.root).abs() <= 4.0 * f64::EPSILON);

    // Certified interval enclosure around the root bracket must contain 0.
    let root_iv = Interval::from_bounds(r1_n.bracket.0, r1_n.bracket.1).unwrap();
    let three = Interval::point(3.0).unwrap();
    let residual_iv = root_iv.exp() - three * root_iv - Interval::ONE;

    assert!(residual_iv.contains(0.0));
}

#[test]
fn dynamic_and_static_forward_ad_agree_with_finite_differences() {
    fn objective<T: Elementary + From<f64> + Copy>(v: &[T]) -> T {
        let [a, b, c] = [v[0], v[1], v[2]];
        (a * b).sin() + (b * b + c * c + T::from(1.0)).ln() * a.exp()
    }

    let p = [0.6_f64, -0.8, 1.1];

    let (v_static, g_static) = gradient(|x: [Jet<f64, 3>; 3]| objective(&x), p);
    let (v_hess, g_hess, h_static) = hessian_forward(|x: [HyperDual<f64>; 3]| objective(&x), p);

    let mut g_dyn = [0.0_f64; 3];
    let v_dyn = gradient_into(objective::<Dual<f64>>, &p, &mut g_dyn).unwrap();

    let mut g_hdyn = [0.0_f64; 3];
    let mut h_buf = [0.0_f64; 9];
    let v_hdyn = hessian_forward_into(
        objective::<HyperDual<f64>>,
        &p,
        &mut g_hdyn,
        MatrixViewMut::from_row_major(&mut h_buf, 3, 3).unwrap(),
    )
    .unwrap();

    let h_view = MatrixView::from_row_major(&h_buf, 3, 3).unwrap();

    assert!((v_static - v_dyn).abs() <= 1e-14);
    assert!((v_static - v_hess).abs() <= 1e-14);
    assert!((v_static - v_hdyn).abs() <= 1e-14);

    for i in 0..3 {
        assert!((g_static[i] - g_dyn[i]).abs() <= 1e-14);
        assert!((g_static[i] - g_hess[i]).abs() <= 1e-14);
        assert!((g_static[i] - g_hdyn[i]).abs() <= 1e-14);

        for j in 0..3 {
            assert!((h_static[i][j] - h_view[(i, j)]).abs() <= 1e-13);
        }
    }

    // Vector map R^3 -> R^2: jacobian_forward vs jacobian_forward_into vs finite differences.
    let (_, j_static) = jacobian_forward(
        |[a, b, c]: [Jet<f64, 3>; 3]| [a * b.exp() + c, (a * a + c * c).sqrt() - b.cos()],
        p,
    );

    let mut j_buf = [0.0_f64; 6];
    jacobian_forward_into(
        |x, out| {
            out[0] = x[0] * x[1].exp() + x[2];
            out[1] = (x[0] * x[0] + x[2] * x[2]).sqrt() - x[1].cos();
        },
        &p,
        MatrixViewMut::from_col_major(&mut j_buf, 2, 3).unwrap(),
    )
    .unwrap();

    let j_view = MatrixView::from_col_major(&j_buf, 2, 3).unwrap();
    let j_fd = jacobian(
        |[a, b, c]: [f64; 3]| [a * b.exp() + c, (a * a + c * c).sqrt() - b.cos()],
        p,
        [1e-6; 3],
    )
    .unwrap();

    for i in 0..2 {
        for j in 0..3 {
            assert!((j_static[i][j] - j_view[(i, j)]).abs() <= 1e-14);
            assert!((j_static[i][j] - j_fd[i][j]).abs() <= 1e-8 * j_static[i][j].abs().max(1.0));
        }
    }
}

#[test]
fn complex_step_dual_richardson_and_special_ad_agree() {
    fn analytic<T: Elementary + From<f64> + Copy>(x: T) -> T {
        let s = x.sin();
        let c = x.cos();
        x.exp() / (s * s * s + c * c * c)
    }

    for x in [-0.4_f64, 0.25, 1.5] {
        let (_, d_dual) = derivative(analytic::<Dual<f64>>, x);
        let d_cs = complex_step(analytic::<Complex<f64>>, x).unwrap();
        let d_rich = richardson(analytic::<f64>, x).unwrap();

        assert!(d_rich.converged);
        assert!((d_cs - d_dual).abs() <= 8.0 * f64::EPSILON * d_dual.abs().max(1.0));
        assert!((d_rich.value - d_dual).abs() <= 1e-11 * d_dual.abs().max(1.0));
    }

    // erf / erfc derivatives on Dual, HyperDual, and Jet match Richardson & HyperDual.
    for x in [-1.2_f64, 0.0, 0.75] {
        let (v_erf, d1_erf) = derivative(|t: Dual<f64>| t.erf(), x);
        let (v_h, d1_h, d2_h) = second_derivative(|t: HyperDual<f64>| t.erf(), x);
        let (_, [d1_j]) = gradient(|[t]: [Jet<f64, 1>; 1]| t.erf(), [x]);
        let r1 = richardson(broomstick::core::special::erf, x).unwrap();
        let r2 = richardson(|t| derivative(|u: Dual<f64>| u.erf(), t).1, x).unwrap();

        assert_eq!(v_erf, v_h);
        assert!((d1_erf - d1_h).abs() <= 2.0 * f64::EPSILON);
        assert!((d1_erf - d1_j).abs() <= 2.0 * f64::EPSILON);
        assert!((d1_erf - r1.value).abs() <= 1e-11);
        assert!((d2_h - r2.value).abs() <= 1e-11);

        // HyperDual feeds directly into safeguarded Halley root finding for erf(x) = 0.5.
        let (vc, d1c, d2c) = second_derivative(|t: HyperDual<f64>| t.erfc(), x);

        assert!((vc + v_h - 1.0).abs() <= 4.0 * f64::EPSILON);
        assert!((d1c + d1_h).abs() <= 4.0 * f64::EPSILON);
        assert!((d2c + d2_h).abs() <= 4.0 * f64::EPSILON);
    }

    let root = halley(0.0_f64, 1.0, 0.5, |x| {
        let (v, d1, d2) = second_derivative(|t: HyperDual<f64>| t.erf(), x);
        (v - 0.5, d1, d2)
    })
    .unwrap();

    assert!((root.root - broomstick::core::special::erfinv(0.5_f64)).abs() <= 4.0 * f64::EPSILON);
}

#[test]
fn chebyshev_curve_makima_and_improper_fixed_quadrature_agree() {
    let f = |x: f64| (1.1 * x).cos() + 0.3 * x.exp();
    let cheb = ChebyshevCurve::from_fn(-1.0, 2.5, 29, f).unwrap();
    let opts = AdaptiveOptions::default()
        .with_abs_tol(1e-12)
        .with_rel_tol(1e-12);

    // ChebyshevCurve derivatives match Richardson; integral matches gauss_kronrod & fixed rules.
    for x in [-0.75, 0.1, 1.4, 2.2] {
        let (_, slope) = cheb.sample_with_slope(x).unwrap();
        let rich = richardson(f, x).unwrap();

        assert!((slope - rich.value).abs() <= 1e-10);
    }

    let cheb_int = cheb.integrate();
    let gk_int = opts.gauss_kronrod(-1.0, 2.5, f).unwrap().value;
    let gl15_int = gauss_legendre_15(-1.0, 2.5, f).unwrap();
    let cc28_int = clenshaw_curtis(-1.0, 2.5, 28, f).unwrap();

    assert!((cheb_int - gk_int).abs() <= 1e-12);
    assert!((cheb_int - gl15_int).abs() <= 1e-12);
    assert!((cheb_int - cc28_int).abs() <= 1e-12);

    // Makima stays flat (zero overshoot) across a step plateau and integrates consistently.
    let step_x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let step_y = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let makima =
        Curve::from_slices(&step_x, &step_y, Boundary::Clamp, Interpolation::Makima).unwrap();

    for i in 0..=60 {
        let x = f64::from(i) * 0.1;
        let y = makima.sample(x).unwrap();

        assert!(
            (-1e-12..=1.0 + 1e-12).contains(&y),
            "overshoot at x={x}: {y}"
        );
    }

    // Breakpoint-aware gauss_kronrod integrates Makima curve in one pass without subdividing kinks.
    let bp_int = opts
        .with_breakpoints(&step_x)
        .gauss_kronrod(0.0, 6.0, |x| makima.sample(x).unwrap())
        .unwrap();

    assert!(bp_int.converged);
    assert!((bp_int.value - integrate_curve(&makima).unwrap()).abs() <= 1e-12);

    // Improper integrals against exact analytic tails.
    let g_half = integrate_semi_infinite_upper(0.0, |x| (-x * x).exp()).unwrap();
    let l_exp = integrate_semi_infinite_lower(0.0, f64::exp).unwrap();
    let cauchy = integrate_infinite(|x| 1.0 / (1.0 + x * x)).unwrap();

    assert!((g_half.value - 0.5 * core::f64::consts::PI.sqrt()).abs() <= 1e-10);
    assert!((l_exp.value - 1.0).abs() <= 1e-10);
    assert!((cauchy.value - core::f64::consts::PI).abs() <= 1e-10);
}

#[test]
fn reverse_ad_and_taylor_agree_with_forward_dual_and_complex_step() {
    // Compare ReverseTape (both scratch & owned), Dual, Jet, and complex_step to < 1e-13.
    let p = [0.65_f64, -0.45, 1.25, 0.85];

    let f_dual = |v: &[Dual<f64>]| {
        let [a, b, c, d] = [v[0], v[1], v[2], v[3]];
        (a * b).sin() * c.exp() + (b * b + d * d + 1.0).ln() + a.erf() - (c / d).atan()
    };

    let mut g_dual = [0.0_f64; 4];
    let val_dual = gradient_into(f_dual, &p, &mut g_dual).unwrap();

    let mut scratch = [TapeNode::<f64>::empty(); 64];
    let tape = ReverseTape::from_scratch(&mut scratch);
    let va = tape.var(p[0]);
    let vb = tape.var(p[1]);
    let vc = tape.var(p[2]);
    let vd = tape.var(p[3]);
    let out =
        (va * vb).sin() * vc.exp() + (vb * vb + vd * vd + 1.0).ln() + va.erf() - (vc / vd).atan();

    let mut adj = [0.0_f64; 64];
    let mut g_rev = [0.0_f64; 4];
    tape.gradient_with_scratch(&[va, vb, vc, vd], out, &mut adj, &mut g_rev)
        .unwrap();

    assert!((out.value() - val_dual).abs() <= 1e-14);

    for i in 0..4 {
        assert!(
            (g_rev[i] - g_dual[i]).abs() <= 1e-13 * g_dual[i].abs().max(1.0),
            "axis {i}: rev={}, dual={}",
            g_rev[i],
            g_dual[i]
        );
    }

    // Univariate analytic composite: ReverseTape, Taylor<f64, 11>, Dual, HyperDual, and complex_step.
    let x0 = 0.4_f64;
    let (_, d1_dual) = derivative(|x: Dual<f64>| (x.sin() * x.exp()) / (x * x + 1.0), x0);
    let (v_hd, d1_hd, d2_hd) =
        second_derivative(|x: HyperDual<f64>| (x.sin() * x.exp()) / (x * x + 1.0), x0);
    let d1_cs = complex_step(
        |z: Complex<f64>| (z.sin() * z.exp()) / (z * z + Complex::from(1.0)),
        x0,
    )
    .unwrap();

    let mut rnodes = [TapeNode::<f64>::empty(); 32];
    let rtape = ReverseTape::from_scratch(&mut rnodes);
    let rx = rtape.var(x0);
    let rout = (rx.sin() * rx.exp()) / (rx * rx + 1.0);
    let mut radj = [0.0_f64; 32];
    rtape.backward_into(rout, &mut radj).unwrap();
    let d1_rev = radj[rx.id()];

    let t_derivs: [f64; 11] =
        taylor_derivatives(|t: Taylor<f64, 11>| (t.sin() * t.exp()) / (t * t + 1.0), x0);

    assert!((t_derivs[0] - v_hd).abs() <= 1e-14);
    assert!((t_derivs[1] - d1_dual).abs() <= 1e-13);
    assert!((t_derivs[1] - d1_hd).abs() <= 1e-13);
    assert!((t_derivs[1] - d1_cs).abs() <= 1e-13);
    assert!((d1_rev - d1_dual).abs() <= 1e-13);
    assert!((d1_rev - d1_cs).abs() <= 1e-13);
    assert!((t_derivs[2] - d2_hd).abs() <= 1e-13);

    // Order-10 exact derivative check on 1 / (1 - x): f^(k)(x) = k! / (1 - x)^(k + 1).
    let inv_derivs: [f64; 11] = taylor_derivatives(|t: Taylor<f64, 11>| (1.0 - t).recip(), 0.25);
    let mut fact = 1.0_f64;

    for (k, &got) in inv_derivs.iter().enumerate() {
        if k > 0 {
            fact *= k as f64;
        }

        let exact = fact / (0.75_f64).powi((k + 1) as i32);
        assert!(
            (got - exact).abs() <= 1e-12 * exact.abs(),
            "order {k}: got={got}, exact={exact}"
        );
    }
}

#[test]
fn bsplines_nurbs_surrogates_and_multivariate_cubature_cross_check() {
    // 1. B-spline curve derivatives match Richardson extrapolation; B-spline surface integrates
    //    consistently under both Genz–Malik and Smolyak sparse grids!
    let bcurve =
        BSplineCurve::clamped_uniform(3, vec![0.1, 1.3, -0.4, 2.1, 0.7, 1.5], (0.0, 2.0)).unwrap();

    for u in [0.25, 0.9, 1.6] {
        let ds = bcurve.derivatives(u, 2).unwrap();
        let r1 = richardson(|t| bcurve.sample(t).unwrap(), u).unwrap();
        let r2 = richardson(|t| bcurve.derivative(t).unwrap(), u).unwrap();

        assert!((ds[1] - r1.value).abs() <= 1e-10);
        assert!((ds[2] - r2.value).abs() <= 1e-9);
    }

    // NURBS exact circle tangent matches Richardson derivative.
    let circle = NurbsCurve::<2>::unit_circle();
    let t_an = circle.derivative(0.18).unwrap();
    let rx = richardson(|u| circle.sample(u).unwrap()[0], 0.18).unwrap();
    let ry = richardson(|u| circle.sample(u).unwrap()[1], 0.18).unwrap();

    assert!((t_an[0] - rx.value).abs() <= 1e-10);
    assert!((t_an[1] - ry.value).abs() <= 1e-10);

    // 2. B-spline surface integrated via Genz–Malik, Smolyak, and QMC all agree.
    let ku = vec![0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0];
    let kv = vec![0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0];
    let ctrl: Vec<f64> = (0..16).map(|i| ((i as f64) * 0.4).sin() + 1.0).collect();
    let surf = BSplineSurface::new(2, 2, ku, kv, ctrl).unwrap();

    let igm = genz_malik(&[0.0, 0.0], &[1.0, 1.0], |p| {
        surf.sample(p[0], p[1]).unwrap()
    })
    .unwrap();
    let ism = smolyak_clenshaw_curtis(&[0.0, 0.0], &[1.0, 1.0], 5, |p| {
        surf.sample(p[0], p[1]).unwrap()
    })
    .unwrap();
    let iqmc = qmc_integrate(&[0.0, 0.0], &[1.0, 1.0], |p| {
        surf.sample(p[0], p[1]).unwrap()
    })
    .unwrap();

    assert!(igm.converged);
    assert!((igm.value - ism.value).abs() <= 1e-5);
    assert!((igm.value - iqmc.value).abs() <= 1e-3);

    // 3. Scattered RBF and GP surrogates agree on a smooth 2D benchmark surface.
    let mut sites_owned = Vec::new();
    let mut vals = Vec::new();

    for i in 0..5 {
        for j in 0..5 {
            let x = -1.0 + 0.5 * (i as f64);
            let y = -1.0 + 0.5 * (j as f64);
            sites_owned.push([x, y]);
            vals.push((0.7 * x).cos() + (0.6 * y).sin() + 0.2 * x * y);
        }
    }

    let sites: Vec<&[f64]> = sites_owned.iter().map(|s| s.as_slice()).collect();
    let rbf = RbfInterpolator::new(&sites, &vals, RbfKernel::ThinPlateSpline).unwrap();
    let gp = GaussianProcess::fit(
        &sites,
        &vals,
        GpKernel::SquaredExponential {
            length_scale: 1.5,
            variance: 1.0,
        },
        1e-9,
    )
    .unwrap();

    for q in [[0.15, -0.25], [-0.4, 0.35], [0.6, 0.1]] {
        let truth = (0.7 * q[0]).cos() + (0.6 * q[1]).sin() + 0.2 * q[0] * q[1];
        let p_rbf = rbf.predict(&q).unwrap();
        let p_gp = gp.predict(&q).unwrap();

        assert!((p_rbf - truth).abs() < 1e-2);
        assert!((p_gp.mean - truth).abs() < 1e-2);
        assert!(p_gp.std_dev >= 0.0 && p_gp.std_dev < 0.05);
    }
}

#[test]
fn smooth_primitives_agree_with_dual_hyperdual_taylor_complex_step_and_jets_at_extremes() {
    let eps = 0.05_f64;
    let xs = [-1e6_f64, -10.0, -0.35, 0.0, 0.42, 3.7, 1e6];

    for &x in &xs {
        // 1. smooth_abs vs Dual, HyperDual, Taylor<f64, 4>, complex_step, smooth_abs_jet.
        let j_abs = smooth::smooth_abs_jet(x, eps);
        let (v_d, d1_d) = derivative(|t: Dual<f64>| smooth::smooth_abs(t, eps), x);
        let (_, d1_h, d2_h) = second_derivative(|t: HyperDual<f64>| smooth::smooth_abs(t, eps), x);
        let t_abs: [f64; 4] = taylor_derivatives(|t: Taylor<f64, 4>| smooth::smooth_abs(t, eps), x);
        let d1_cs = complex_step(|z: Complex<f64>| smooth::smooth_abs(z, eps), x).unwrap();

        let r_scale = x.abs().max(eps);

        assert!((j_abs.value - v_d).abs() <= 1e-13 * j_abs.value.abs().max(1.0));
        assert!((j_abs.d1 - d1_d).abs() <= 1e-13 * j_abs.d1.abs().max(1.0));
        assert!((j_abs.d1 - d1_h).abs() <= 1e-13 * j_abs.d1.abs().max(1.0));
        assert!((j_abs.d1 - d1_cs).abs() <= 1e-13 * j_abs.d1.abs().max(1.0));
        assert!((j_abs.d2 - d2_h).abs() <= 1e-13 * j_abs.d2.abs().max(1.0 / r_scale));
        assert!(
            (j_abs.d3 - t_abs[3]).abs() <= 1e-13 * j_abs.d3.abs().max(1.0 / (r_scale * r_scale))
        );

        if x.abs() <= 0.5 {
            assert!((j_abs.d2 - d2_h).abs() <= 1e-13 * j_abs.d2.abs().max(1e-30));
            assert!((j_abs.d3 - t_abs[3]).abs() <= 1e-13 * j_abs.d3.abs().max(1e-30));
        }

        // 2. smooth_max vs Dual, HyperDual, Taylor<f64, 4>, complex_step, smooth_max_jet.
        let b = 0.25_f64;
        let j_max = smooth::smooth_max_jet(x, b, eps);
        let (vm, d1m) = derivative(
            |t: Dual<f64>| smooth::smooth_max(t, Dual::constant(b), eps),
            x,
        );
        let (_, _, d2m) = second_derivative(
            |t: HyperDual<f64>| smooth::smooth_max(t, HyperDual::constant(b), eps),
            x,
        );
        let tm: [f64; 4] = taylor_derivatives(
            |t: Taylor<f64, 4>| smooth::smooth_max(t, Taylor::constant(b), eps),
            x,
        );
        let d1m_cs = complex_step(
            |z: Complex<f64>| smooth::smooth_max(z, Complex::from(b), eps),
            x,
        )
        .unwrap();

        let rm_scale = (x - b).abs().max(eps);

        assert!((j_max.value - vm).abs() <= 1e-13 * j_max.value.abs().max(1.0));
        assert!((j_max.d1 - d1m).abs() <= 1e-13 * j_max.d1.abs().max(1e-30));
        assert!((j_max.d1 - d1m_cs).abs() <= 1e-13 * j_max.d1.abs().max(1e-30));
        assert!((j_max.d2 - d2m).abs() <= 1e-13 * j_max.d2.abs().max(1.0 / rm_scale));
        assert!(
            (j_max.d3 - tm[3]).abs() <= 1e-13 * j_max.d3.abs().max(1.0 / (rm_scale * rm_scale))
        );

        if (x - b).abs() <= 0.5 {
            assert!((j_max.d2 - d2m).abs() <= 1e-13 * j_max.d2.abs().max(1e-30));
            assert!((j_max.d3 - tm[3]).abs() <= 1e-13 * j_max.d3.abs().max(1e-30));
        }

        // 3. smooth_min, smooth_abs_zero, smooth_clamp, smooth_sqrt_pos: Dual vs complex_step.
        let (_, d_min) = derivative(
            |t: Dual<f64>| smooth::smooth_min(t, Dual::constant(b), eps),
            x,
        );
        let cs_min = complex_step(
            |z: Complex<f64>| smooth::smooth_min(z, Complex::from(b), eps),
            x,
        )
        .unwrap();
        assert!((d_min - cs_min).abs() <= 1e-13 * d_min.abs().max(1e-30));

        let (_, d_az) = derivative(|t: Dual<f64>| smooth::smooth_abs_zero(t, eps), x);
        let cs_az = complex_step(|z: Complex<f64>| smooth::smooth_abs_zero(z, eps), x).unwrap();
        assert!((d_az - cs_az).abs() <= 1e-13 * d_az.abs().max(1e-30));

        let (_, d_cl) = derivative(
            |t: Dual<f64>| smooth::smooth_clamp(t, Dual::constant(-1.5), Dual::constant(2.0), eps),
            x,
        );
        let cs_cl = complex_step(
            |z: Complex<f64>| smooth::smooth_clamp(z, Complex::from(-1.5), Complex::from(2.0), eps),
            x,
        )
        .unwrap();
        assert!((d_cl - cs_cl).abs() <= 1e-13 * d_cl.abs().max(1e-30));

        let (_, d_sq) = derivative(|t: Dual<f64>| smooth::smooth_sqrt_pos(t, eps), x);
        let cs_sq = complex_step(|z: Complex<f64>| smooth::smooth_sqrt_pos(z, eps), x).unwrap();
        assert!((d_sq - cs_sq).abs() <= 1e-13 * d_sq.abs().max(1e-30));

        // 4. smooth_hyp_clamp vs Dual, HyperDual, Taylor<f64, 4>, complex_step, smooth_hyp_clamp_jet.
        let xsat = 1.2_f64;
        let delta = 0.04_f64;
        let j_hc = smooth::smooth_hyp_clamp_jet(x, xsat, delta);
        let (vhc, d1hc) = derivative(
            |t: Dual<f64>| smooth::smooth_hyp_clamp(t, Dual::constant(xsat), delta),
            x,
        );
        let (_, _, d2hc) = second_derivative(
            |t: HyperDual<f64>| smooth::smooth_hyp_clamp(t, HyperDual::constant(xsat), delta),
            x,
        );
        let thc: [f64; 4] = taylor_derivatives(
            |t: Taylor<f64, 4>| smooth::smooth_hyp_clamp(t, Taylor::constant(xsat), delta),
            x,
        );
        let cs_hc = complex_step(
            |z: Complex<f64>| smooth::smooth_hyp_clamp(z, Complex::from(xsat), delta),
            x,
        )
        .unwrap();

        let rh_scale = (xsat - x - delta).abs().max((4.0 * delta * xsat).sqrt());

        assert!((j_hc.value - vhc).abs() <= 1e-13 * j_hc.value.abs().max(1.0));
        assert!((j_hc.d1 - d1hc).abs() <= 1e-13 * j_hc.d1.abs().max(1e-30));
        assert!((j_hc.d1 - cs_hc).abs() <= 1e-13 * j_hc.d1.abs().max(1e-30));
        assert!((j_hc.d2 - d2hc).abs() <= 1e-13 * j_hc.d2.abs().max(1.0 / rh_scale));
        assert!((j_hc.d3 - thc[3]).abs() <= 1e-13 * j_hc.d3.abs().max(1.0 / (rh_scale * rh_scale)));

        if (x - xsat).abs() <= 1.5 {
            assert!((j_hc.d2 - d2hc).abs() <= 1e-13 * j_hc.d2.abs().max(1e-30));
            assert!((j_hc.d3 - thc[3]).abs() <= 1e-13 * j_hc.d3.abs().max(1e-30));
        }

        // 5. smooth_step_sigmoid vs Dual, HyperDual, Taylor<f64, 4>, smooth_step_sigmoid_jet.
        let j_sig = smooth::smooth_step_sigmoid_jet(x, 0.1, 0.5);
        let (vs, d1s) = derivative(|t: Dual<f64>| smooth::smooth_step_sigmoid(t, 0.1, 0.5), x);
        let (_, _, d2s) = second_derivative(
            |t: HyperDual<f64>| smooth::smooth_step_sigmoid(t, 0.1, 0.5),
            x,
        );
        let ts: [f64; 4] = taylor_derivatives(
            |t: Taylor<f64, 4>| smooth::smooth_step_sigmoid(t, 0.1, 0.5),
            x,
        );

        assert!((j_sig.value - vs).abs() <= 1e-13);
        assert!((j_sig.d1 - d1s).abs() <= 1e-13 * j_sig.d1.abs().max(1e-30));
        assert!((j_sig.d2 - d2s).abs() <= 1e-13 * j_sig.d2.abs().max(1e-30));
        assert!((j_sig.d3 - ts[3]).abs() <= 1e-13 * j_sig.d3.abs().max(1e-30));
    }

    // 6. smooth_exp_lim across both exponential (x < x_max) and linear-tail (x > x_max, up to 1e6!).
    for &x in &[-10.0_f64, 0.0, 20.0, 40.5, 100.0, 1e6] {
        let xm = 40.0;
        let j_el = smooth::smooth_exp_lim_jet(x, xm);
        let (vel, d1el) = derivative(|t: Dual<f64>| smooth::smooth_exp_lim(t, xm), x);
        let (_, _, d2el) = second_derivative(|t: HyperDual<f64>| smooth::smooth_exp_lim(t, xm), x);
        let tel: [f64; 4] =
            taylor_derivatives(|t: Taylor<f64, 4>| smooth::smooth_exp_lim(t, xm), x);
        let cs_el = complex_step(|z: Complex<f64>| smooth::smooth_exp_lim(z, xm), x).unwrap();

        assert!((j_el.value - vel).abs() <= 1e-13 * j_el.value.abs().max(1.0));
        assert!((j_el.d1 - d1el).abs() <= 1e-13 * j_el.d1.abs().max(1.0));
        assert!((j_el.d1 - cs_el).abs() <= 1e-13 * j_el.d1.abs().max(1.0));

        if x <= xm + 5.0 {
            assert!((j_el.d2 - d2el).abs() <= 1e-13 * j_el.d2.abs().max(1e-30));
            assert!((j_el.d3 - tel[3]).abs() <= 1e-13 * j_el.d3.abs().max(1e-30));
        } else {
            let em = xm.exp();
            assert!((j_el.d2 - d2el).abs() <= 1e-12 * em);
            assert!((j_el.d3 - tel[3]).abs() <= 1e-12 * em);
            assert!(j_el.d2.is_finite() && j_el.d2 > 0.0);
            assert!(j_el.d3.is_finite() && j_el.d3 < 0.0);
        }
    }

    // 7. smooth_max_lse, smooth_min_lse, smooth_step, smoother_step: Dual vs complex_step.
    for &x in &[-5.0_f64, 0.35, 0.72, 5.0] {
        let (_, d_lse) = derivative(
            |t: Dual<f64>| smooth::smooth_max_lse(t, Dual::constant(0.5), 0.2),
            x,
        );
        let cs_lse = complex_step(
            |z: Complex<f64>| smooth::smooth_max_lse(z, Complex::from(0.5), 0.2),
            x,
        )
        .unwrap();
        assert!((d_lse - cs_lse).abs() <= 1e-13 * d_lse.abs().max(1e-30));

        let (_, d_st) = derivative(|t: Dual<f64>| smooth::smooth_step(t, 0.0, 1.0), x);
        let cs_st = complex_step(|z: Complex<f64>| smooth::smooth_step(z, 0.0, 1.0), x).unwrap();
        assert!((d_st - cs_st).abs() <= 1e-13);

        let (_, d_str) = derivative(|t: Dual<f64>| smooth::smoother_step(t, 0.0, 1.0), x);
        let cs_str = complex_step(|z: Complex<f64>| smooth::smoother_step(z, 0.0, 1.0), x).unwrap();
        assert!((d_str - cs_str).abs() <= 1e-13);
    }

    // 8. ReverseTape matches Dual on a smooth MOSFET-like composite expression.
    let mut nodes = [TapeNode::<f64>::empty(); 64];
    let tape = ReverseTape::from_scratch(&mut nodes);
    let vg = tape.var(0.85_f64);
    let vd = tape.var(1.10_f64);
    let vth = 0.4_f64;
    let vov = (vg - vth + ((vg - vth) * (vg - vth) + 1e-4).sqrt()) * 0.5;
    let out = vov * vov * (vd / (vd + 0.1));
    let mut adj = [0.0_f64; 64];
    let mut g_rev = [0.0_f64; 2];
    tape.gradient_with_scratch(&[vg, vd], out, &mut adj, &mut g_rev)
        .unwrap();

    let mut g_dual = [0.0_f64; 2];
    gradient_into(
        |p: &[Dual<f64>]| {
            let vov_d = smooth::smooth_max(p[0] - vth, Dual::<f64>::constant(0.0), 1e-2);
            vov_d * vov_d * (p[1] / (p[1] + 0.1))
        },
        &[0.85, 1.10],
        &mut g_dual,
    )
    .unwrap();

    assert!((g_rev[0] - g_dual[0]).abs() <= 1e-13);
    assert!((g_rev[1] - g_dual[1]).abs() <= 1e-13);
}

#[test]
fn smooth_exp_lim_diode_circuit_converges_under_newton_broyden_and_anderson() {
    // 2-node nonlinear diode-resistor bridge initialized far into extreme forward bias
    // (V = [50.0, 25.0], V/Vt = 2000 -> plain exp() would overflow to Inf!).
    let is = 1e-14_f64;
    let vt = 0.02585_f64;
    let r_load = 1_000.0_f64;
    let vdd = 3.3_f64;
    let x_max = 35.0_f64;

    let residual = |v: &[f64], f: &mut [f64]| {
        let id1 = is * (smooth::smooth_exp_lim((v[0] - v[1]) / vt, x_max) - 1.0);
        let id2 = is * (smooth::smooth_exp_lim(v[1] / vt, x_max) - 1.0);
        f[0] = (v[0] - vdd) / r_load + id1;
        f[1] = id2 - id1 + v[1] / (5.0 * r_load);
    };

    let jacobian = |v: &[f64], j: &mut [f64]| {
        let g1 = is * smooth::smooth_exp_lim_jet((v[0] - v[1]) / vt, x_max).d1 / vt;
        let g2 = is * smooth::smooth_exp_lim_jet(v[1] / vt, x_max).d1 / vt;
        j[0] = 1.0 / r_load + g1;
        j[1] = -g1;
        j[2] = -g1;
        j[3] = g1 + g2 + 1.0 / (5.0 * r_load);
    };

    let mut v_newton = [50.0_f64, 25.0];
    let rep_n = damped_newton_solve(
        &mut v_newton,
        DampedNewtonOptions::default().with_tol(1e-12),
        residual,
        jacobian,
    )
    .unwrap();

    let mut v_broy = [1.8_f64, 0.9];
    let rep_b = broyden_solve(
        &mut v_broy,
        BroydenOptions::default().with_tol(1e-12),
        residual,
    )
    .unwrap();

    assert!(rep_n.converged);
    assert!(rep_b.converged);
    assert!((v_newton[0] - v_broy[0]).abs() < 1e-10);
    assert!((v_newton[1] - v_broy[1]).abs() < 1e-10);
    // Physical dual-diode forward drop ~ 1.3-1.5 V, mid node ~ 0.65-0.75 V.
    assert!(v_newton[0] > 1.0 && v_newton[0] < 2.0);
    assert!(v_newton[1] > 0.5 && v_newton[1] < 1.0);

    // Verify AndersonAccelerator step_into works smoothly with zero buffer reallocation.
    let mut aa = AndersonAccelerator::new(2, 4, AndersonOptions::default()).unwrap();
    let mut x = [0.2_f64, 0.4];
    let mut g = [0.0_f64; 2];
    let mut next = [0.0_f64; 2];

    for _ in 0..25 {
        g[0] = 0.5 * x[0].cos() + 0.1 * x[1];
        g[1] = 0.5 * x[1].sin() + 0.1 * x[0] + 0.2;
        aa.step_into(&x, &g, &mut next).unwrap();
        x = next;
    }

    assert!((x[0] - (0.5 * x[0].cos() + 0.1 * x[1])).abs() < 1e-11);
    assert!((x[1] - (0.5 * x[1].sin() + 0.1 * x[0] + 0.2)).abs() < 1e-11);
}

#[test]
fn aaa_rational_monotone_nd_and_sparse_grid_derivatives_match_richardson() {
    // 1. AAA barycentric rational analytic derivative matches Richardson extrapolation on tan(x).
    let xs: Vec<f64> = (0..100).map(|i| -1.4 + 2.8 * (i as f64) / 99.0).collect();
    let ys: Vec<f64> = xs.iter().map(|&x| x.tan()).collect();
    let aaa = AaaApproximant::fit(&xs, &ys, AaaOptions::default().with_tol(1e-13)).unwrap();

    for &x in &[-0.95_f64, 0.0, 0.77, aaa.support_nodes()[0]] {
        let (_, dv) = aaa.eval_with_derivative(x).unwrap();
        let r = richardson(|t| aaa.eval(t).unwrap(), x).unwrap();
        assert!((dv - r.value).abs() <= 1e-10 * dv.abs().max(1.0));
    }

    // 2. MonotoneBicubicGrid and MonotoneTricubicGrid gradients match Richardson extrapolation.
    let bx = vec![0.0, 0.3, 0.8, 1.5];
    let by = vec![0.0, 0.4, 1.0, 1.6];
    let mut bvals = Vec::with_capacity(bx.len() * by.len());

    for &x in &bx {
        for &y in &by {
            bvals.push((0.8 * x).exp() * (y / (y + 0.5)));
        }
    }

    let m2 = MonotoneBicubicGrid::new(
        [
            Axis::new(bx, Boundary::Clamp),
            Axis::new(by, Boundary::Clamp),
        ],
        bvals,
        true,
    )
    .unwrap();

    let pt2 = [0.55, 0.65];
    let (_, g2) = m2.sample_with_gradient(pt2).unwrap();
    let r2x = richardson(|t| m2.sample([t, pt2[1]]).unwrap(), pt2[0]).unwrap();
    let r2y = richardson(|t| m2.sample([pt2[0], t]).unwrap(), pt2[1]).unwrap();
    assert!((g2[0] - r2x.value).abs() <= 1e-9 * g2[0].abs().max(1.0));
    assert!((g2[1] - r2y.value).abs() <= 1e-9 * g2[1].abs().max(1.0));

    let tx = vec![0.0, 0.5, 1.2];
    let ty = vec![0.0, 0.4, 1.0];
    let tz = vec![0.0, 0.6, 1.4];
    let mut tvals = Vec::with_capacity(tx.len() * ty.len() * tz.len());

    for &x in &tx {
        for &y in &ty {
            for &z in &tz {
                tvals.push(x * x + y * (1.0 + z));
            }
        }
    }

    let m3 = MonotoneTricubicGrid::new(
        [
            Axis::new(tx, Boundary::Clamp),
            Axis::new(ty, Boundary::Clamp),
            Axis::new(tz, Boundary::Clamp),
        ],
        tvals,
        true,
    )
    .unwrap();

    let pt3 = [0.75, 0.62, 0.91];
    let (_, g3) = m3.sample_with_gradient(pt3).unwrap();
    let r3x = richardson(|t| m3.sample([t, pt3[1], pt3[2]]).unwrap(), pt3[0]).unwrap();
    let r3y = richardson(|t| m3.sample([pt3[0], t, pt3[2]]).unwrap(), pt3[1]).unwrap();
    let r3z = richardson(|t| m3.sample([pt3[0], pt3[1], t]).unwrap(), pt3[2]).unwrap();
    assert!((g3[0] - r3x.value).abs() <= 1e-9 * g3[0].abs().max(1.0));
    assert!((g3[1] - r3y.value).abs() <= 1e-9 * g3[1].abs().max(1.0));
    assert!((g3[2] - r3z.value).abs() <= 1e-9 * g3[2].abs().max(1.0));

    // 3. SparseChebyshevGrid 3D gradient agrees with Richardson extrapolation.
    let sg = SparseChebyshevGrid::from_fn(&[(-1.0, 1.0), (0.0, 2.0), (1.0, 3.0)], 4, |p| {
        (0.5 * p[0]).sin() + (0.3 * p[1]).exp() * p[2]
    })
    .unwrap();
    let q3 = [0.23, 1.15, 2.4];
    let (_, gs) = sg.sample_with_gradient(&q3).unwrap();

    for axis in 0..3 {
        let r = richardson(
            |t| {
                let mut p = q3;
                p[axis] = t;
                sg.sample(&p).unwrap()
            },
            q3[axis],
        )
        .unwrap();
        assert!((gs[axis] - r.value).abs() <= 1e-9 * gs[axis].abs().max(1.0));
    }
}

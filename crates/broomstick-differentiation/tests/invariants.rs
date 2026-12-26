//! Integration tests for numerical and automatic differentiation invariants.

use broomstick_core::{Elementary, Float, Zero};
use broomstick_differentiation::{
    Dual, HyperDual, Jet, gradient, hessian_forward, jacobian, jacobian_forward,
};

/// Minimal complex arithmetic for complex-step derivative verification
/// (`f'(x) ≈ Im(f(x + i*h)) / h` with `h = 1e-30`, free of subtractive cancellation).
#[derive(Clone, Copy)]
struct C(f64, f64);

impl C {
    fn add(self, o: Self) -> Self {
        Self(self.0 + o.0, self.1 + o.1)
    }

    fn mul(self, o: Self) -> Self {
        Self(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }

    fn div(self, o: Self) -> Self {
        let d = o.0 * o.0 + o.1 * o.1;
        Self(
            (self.0 * o.0 + self.1 * o.1) / d,
            (self.1 * o.0 - self.0 * o.1) / d,
        )
    }

    fn exp(self) -> Self {
        let e = self.0.exp();
        Self(e * self.1.cos(), e * self.1.sin())
    }

    fn ln(self) -> Self {
        Self(self.0.hypot(self.1).ln(), self.1.atan2(self.0))
    }

    fn sin(self) -> Self {
        Self(self.0.sin() * self.1.cosh(), self.0.cos() * self.1.sinh())
    }

    fn cos(self) -> Self {
        Self(self.0.cos() * self.1.cosh(), -self.0.sin() * self.1.sinh())
    }

    fn sqrt(self) -> Self {
        let r = self.0.hypot(self.1);
        let u = r.midpoint(self.0).sqrt();
        let v = self.1 / (2.0 * u);
        Self(u, v)
    }
}

fn complex_step(f: impl Fn(C) -> C, x: f64) -> (f64, f64) {
    let h = 1e-30;
    let out = f(C(x, h));
    (out.0, out.1 / h)
}

#[test]
fn dual_matches_complex_step_oracle_across_elementary_compositions() {
    let points = [-1.7_f64, -0.45, 0.2, 0.85, 1.6, 2.4];

    for x in points {
        // Composition 1: exp(sin(x)) / sqrt(x^2 + 1) + ln(x^2 + 2) * cos(x).
        let dual_out = {
            let t = Dual::variable(x);
            t.sin().exp() / (t * t + 1.0).sqrt() + (t * t + 2.0).ln() * t.cos()
        };

        let (val, deriv) = complex_step(
            |z| {
                let z2 = z.mul(z);
                let num = z.sin().exp();
                let den = z2.add(C(1.0, 0.0)).sqrt();
                let term2 = z2.add(C(2.0, 0.0)).ln().mul(z.cos());
                num.div(den).add(term2)
            },
            x,
        );

        assert!((dual_out.value() - val).abs() <= 1e-14 * val.abs().max(1.0));
        assert!(
            (dual_out.tangent() - deriv).abs() <= 1e-13 * deriv.abs().max(1.0),
            "x={x}: dual={}, oracle={deriv}",
            dual_out.tangent()
        );
    }
}

#[test]
fn jet_forward_jacobian_matches_central_finite_differences_and_chain_rule() {
    let eval = |x: &[Dual<f64>]| -> [Dual<f64>; 3] {
        let [a, b, c] = [x[0], x[1], x[2]];
        [
            a.hypot(b) + c.tanh(),
            (a * b).exp() * (c.atan() + 2.0),
            a.atan2(b) + c.powi(3) - (a * a + 1.0).ln(),
        ]
    };

    let point = [1.2_f64, -0.7, 0.5];

    let (val_ad, j_ad) = jacobian_forward(
        |[a, b, c]: [Jet<f64, 3>; 3]| {
            [
                a.hypot(b) + c.tanh(),
                (a * b).exp() * (c.atan() + 2.0),
                a.atan2(b) + c.powi(3) - (a * a + 1.0).ln(),
            ]
        },
        point,
    );

    // Compare against 1D Dual directional derivatives along each basis vector.
    for col in 0..point.len() {
        let seeded: Vec<Dual<f64>> = (0..point.len())
            .map(|i| Dual::new(point[i], if i == col { 1.0 } else { 0.0 }))
            .collect();
        let out = eval(&seeded);

        for (row, (ad_val, ad_row)) in val_ad.iter().zip(j_ad.iter()).enumerate() {
            assert!((ad_val - out[row].value()).abs() <= 1e-14);
            assert!(
                (ad_row[col] - out[row].tangent()).abs() <= 1e-13,
                "row={row}, col={col}"
            );
        }
    }

    // Compare against finite-difference Jacobian.
    let j_fd = jacobian(
        |[a, b, c]: [f64; 3]| {
            [
                a.hypot(b) + c.tanh(),
                (a * b).exp() * (c.atan() + 2.0),
                a.atan2(b) + c.powi(3) - (a * a + 1.0).ln(),
            ]
        },
        point,
        [1e-6; 3],
    )
    .unwrap();

    for row in 0..3 {
        for col in 0..3 {
            let got = j_ad[row][col];
            let approx = j_fd[row][col];

            assert!(
                (got - approx).abs() <= 1e-8 * got.abs().max(1.0),
                "row={row}, col={col}: ad={got}, fd={approx}"
            );
        }
    }
}

#[test]
fn hyper_dual_hessian_matches_finite_difference_jacobian_of_exact_gradient() {
    fn eval<T: broomstick_core::Elementary + From<f64> + Copy>(x: [T; 3]) -> T {
        let [a, b, c] = x;
        (a * b).sin() * (c * c + T::from(1.0)).sqrt()
            + (a * a + b * b + T::from(2.0)).ln() * c.tanh()
            + (a + c).exp() / (b * b + T::from(1.5))
    }

    let points = [[0.7_f64, -0.4, 0.9], [-1.1, 0.85, -0.35], [0.15, 1.3, 0.6]];

    for point in points {
        let (val_h, grad_h, hess_h) = hessian_forward(|x: [HyperDual<f64>; 3]| eval(x), point);
        let (val_j, grad_j) = gradient(|x: [Jet<f64, 3>; 3]| eval(x), point);

        assert!((val_h - val_j).abs() <= 1e-14 * val_j.abs().max(1.0));

        for i in 0..3 {
            assert!((grad_h[i] - grad_j[i]).abs() <= 1e-13 * grad_j[i].abs().max(1.0));
        }

        // Exact Hessian must match the finite-difference Jacobian of the exact gradient.
        let hess_fd = jacobian(
            |p: [f64; 3]| gradient(|x: [Jet<f64, 3>; 3]| eval(x), p).1,
            point,
            [1e-6; 3],
        )
        .unwrap();

        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(hess_h[i][j], hess_h[j][i]);
                assert!(
                    (hess_h[i][j] - hess_fd[i][j]).abs() <= 1e-8 * hess_h[i][j].abs().max(1.0),
                    "point={point:?} H[{i}][{j}]: ad={}, fd={}",
                    hess_h[i][j],
                    hess_fd[i][j]
                );
            }
        }
    }
}

#[test]
fn hyper_dual_adversarial_hypot_and_atan2_regimes() {
    // hypot(1e200, 1e200): primal = sqrt(2)*1e200, grad = [1/sqrt(2), 1/sqrt(2)],
    // Hxx = Hyy = 1/(2*sqrt(2)*1e200), Hxy = -1/(2*sqrt(2)*1e200).
    let s = 1.0e200_f64;
    let inv_sqrt2 = core::f64::consts::FRAC_1_SQRT_2;
    let (val, grad, hess) = hessian_forward(|[x, y]: [HyperDual<f64>; 2]| x.hypot(y), [s, s]);
    let expected_val = s * core::f64::consts::SQRT_2;
    let expected_h = 0.5 * inv_sqrt2 / s;

    assert!(val.is_finite());
    assert!((val - expected_val).abs() <= 1e-14 * expected_val);
    assert!((grad[0] - inv_sqrt2).abs() <= 1e-14);
    assert!((grad[1] - inv_sqrt2).abs() <= 1e-14);
    assert!((hess[0][0] - expected_h).abs() <= 1e-13 * expected_h);
    assert!((hess[1][1] - expected_h).abs() <= 1e-13 * expected_h);
    assert!((hess[0][1] + expected_h).abs() <= 1e-13 * expected_h);
    assert_eq!(hess[0][1], hess[1][0]);

    // Underflow regime: hypot(1e-200, 1e-200) must avoid squaring underflow.
    let tiny = 1.0e-200_f64;
    let (val_t, grad_t, hess_t) =
        hessian_forward(|[x, y]: [HyperDual<f64>; 2]| x.hypot(y), [tiny, tiny]);
    let expected_val_t = tiny * core::f64::consts::SQRT_2;
    let expected_h_t = 0.5 * inv_sqrt2 / tiny;

    assert!((val_t - expected_val_t).abs() <= 1e-14 * expected_val_t);
    assert!((grad_t[0] - inv_sqrt2).abs() <= 1e-14);
    assert!((grad_t[1] - inv_sqrt2).abs() <= 1e-14);
    assert!((hess_t[0][0] - expected_h_t).abs() <= 1e-13 * expected_h_t);
    assert!((hess_t[0][1] + expected_h_t).abs() <= 1e-13 * expected_h_t);

    // Origin handling for hypot(0, 0): zero tangents stay zero; nonzero tangents yield NaN.
    assert_eq!(
        HyperDual::<f64>::ZERO.hypot(HyperDual::ZERO),
        HyperDual::ZERO
    );

    let hyp_zero = HyperDual::variable(0.0_f64).hypot(HyperDual::ZERO);

    assert_eq!(hyp_zero.value(), 0.0);
    assert!(hyp_zero.eps1().is_nan());
    assert!(hyp_zero.eps2().is_nan());
    assert!(hyp_zero.eps12().is_nan());

    // atan2(1e200, -1e200): primal = 3*pi/4, no intermediate overflow in r^2.
    let (a_val, a_grad, a_hess) =
        hessian_forward(|[x, y]: [HyperDual<f64>; 2]| y.atan2(x), [-s, s]);
    let expected_angle = 3.0 * core::f64::consts::FRAC_PI_4;
    let expected_g = -0.5 / s;

    assert!((a_val - expected_angle).abs() <= 1e-14);
    assert!((a_grad[0] - expected_g).abs() <= 1e-13 * expected_g.abs());
    assert!((a_grad[1] - expected_g).abs() <= 1e-13 * expected_g.abs());
    assert!(a_hess[0][0].is_finite() && a_hess[0][1].is_finite() && a_hess[1][1].is_finite());

    // Scaled directional seeds at (y = 1e200, x = -1e200): theta(u) = atan2(s*(1+u), -s)
    // has theta'(0) = -0.5 and theta''(0) = +0.5 even at scale 1e200.
    let scaled_atan2 = HyperDual::new(s, s, s, 0.0).atan2(HyperDual::constant(-s));

    assert!((scaled_atan2.value() - expected_angle).abs() <= 1e-14);
    assert!((scaled_atan2.eps1() - (-0.5)).abs() <= 1e-14);
    assert!((scaled_atan2.eps2() - (-0.5)).abs() <= 1e-14);
    assert!((scaled_atan2.eps12() - 0.5).abs() <= 1e-14);

    // At scale 1e150, unit-seed Hessian entries (-0.5e-300, 0, +0.5e-300) remain normal floats
    // even though x^2 + y^2 = 2e300 and r^4 = 4e600 would overflow naive formulas.
    let mid = 1.0e150_f64;
    let (_, _, mid_hess) = hessian_forward(|[x, y]: [HyperDual<f64>; 2]| y.atan2(x), [-mid, mid]);
    let expected_mid_h = -0.5e-300_f64;

    assert!((mid_hess[0][0] - expected_mid_h).abs() <= 1e-13 * expected_mid_h.abs());
    assert!(mid_hess[0][1].abs() <= 1e-314);
    assert!((mid_hess[1][1] + expected_mid_h).abs() <= 1e-13 * expected_mid_h.abs());
}

#[test]
fn hyper_dual_exp_exp2_exp_m1_overflow_and_underflow_recovery() {
    // exp(-800) underflows primal to 0, yet e^(-800) * 1e300 is finite & nonzero.
    let expected_first = Dual::new(-800.0_f64, 1.0e300).exp().tangent();
    let hd_under = HyperDual::new(-800.0_f64, 1.0e300, 1.0e300, 1.0e300).exp();

    assert_eq!(hd_under.value(), 0.0);
    assert!(hd_under.eps1().is_finite() && hd_under.eps1() > 0.0);
    assert_eq!(hd_under.eps1(), expected_first);
    assert_eq!(hd_under.eps2(), expected_first);
    assert!(hd_under.eps12().is_finite() && hd_under.eps12() > 0.0);

    // exp(-800) with a = 1e200, b = 1e200: a * b overflows 1e400, yet e^(-800) * a * b ≈ 3.67e52.
    let hd_ab_over = HyperDual::new(-800.0_f64, 1.0e200, 1.0e200, 0.0).exp();
    let expected_ab = broomstick_core::scaled::exp_product(-800.0_f64, 1.0e200, f64::exp) * 1.0e200;

    assert_eq!(hd_ab_over.value(), 0.0);
    assert!(hd_ab_over.eps12().is_finite() && hd_ab_over.eps12() > 0.0);
    assert!((hd_ab_over.eps12() - expected_ab).abs() <= 1e-13 * expected_ab);

    // Asymmetric seeds: eps1 underflows to 0, eps2 is finite, eps12 = e^(-800) * 1e300 recovered.
    let hd_asym = HyperDual::new(-800.0_f64, 1.0, 1.0e300, 0.0).exp();

    assert_eq!(hd_asym.eps1(), 0.0);
    assert_eq!(hd_asym.eps2(), expected_first);
    assert_eq!(hd_asym.eps12(), expected_first);

    // Both eps1 and eps2 individually underflow, yet e^(-800) * (1e20 * 1e20) ≈ 3.67e-308 is finite.
    let hd_both_small = HyperDual::new(-800.0_f64, 1.0e20, 1.0e20, 0.0).exp();
    let expected_small = broomstick_core::scaled::exp_product(-800.0_f64, 1.0e40, f64::exp);

    assert_eq!(hd_both_small.eps1(), 0.0);
    assert_eq!(hd_both_small.eps2(), 0.0);
    assert!(hd_both_small.eps12().is_finite() && hd_both_small.eps12() > 0.0);
    assert!((hd_both_small.eps12() - expected_small).abs() <= 1e-13 * expected_small);

    // exp(800) overflows primal to +inf, yet e^800 * 1e-300 is finite & nonzero.
    let expected_huge_first = Dual::new(800.0_f64, 1.0e-300).exp().tangent();
    let hd_over = HyperDual::new(800.0_f64, 1.0e-300, 1.0e-300, 1.0e-300).exp();

    assert!(hd_over.value().is_infinite() && hd_over.value().is_sign_positive());
    assert_eq!(hd_over.eps1(), expected_huge_first);
    assert_eq!(hd_over.eps2(), expected_huge_first);
    assert!(hd_over.eps12().is_finite() && hd_over.eps12() > 0.0);

    // exp(800) with a = 1e-200, b = 1e-200: a * b underflows 1e-400, yet e^800 * 1e-400 is finite.
    let hd_ab_under = HyperDual::new(800.0_f64, 1.0e-200, 1.0e-200, 0.0).exp();
    let expected_ab_under =
        broomstick_core::scaled::exp_product(800.0_f64, 1.0e-200, f64::exp) * 1.0e-200;

    assert!(hd_ab_under.eps12().is_finite() && hd_ab_under.eps12() > 0.0);
    assert!((hd_ab_under.eps12() - expected_ab_under).abs() <= 1e-13 * expected_ab_under);

    // exp_m1(-800): primal = -1, derivatives recover identically to exp(-800).
    let hd_m1 = HyperDual::new(-800.0_f64, 1.0e300, 1.0e300, 1.0e300).exp_m1();

    assert_eq!(hd_m1.value(), -1.0);
    assert_eq!(hd_m1.eps1(), hd_under.eps1());
    assert_eq!(hd_m1.eps2(), hd_under.eps2());
    assert_eq!(hd_m1.eps12(), hd_under.eps12());

    // exp2(-1100) and exp2(1100) underflow/overflow recovery.
    let hd_exp2_under = HyperDual::new(-1100.0_f64, 1.0e300, 1.0e300, 1.0e300).exp2();
    let dual_exp2_under = Dual::new(-1100.0_f64, 1.0e300).exp2();

    assert_eq!(hd_exp2_under.value(), 0.0);
    assert_eq!(hd_exp2_under.eps1(), dual_exp2_under.tangent());
    assert_eq!(hd_exp2_under.eps2(), dual_exp2_under.tangent());
    assert!(hd_exp2_under.eps12().is_finite() && hd_exp2_under.eps12() > 0.0);

    let hd_exp2_over = HyperDual::new(1100.0_f64, 1.0e-300, 1.0e-300, 1.0e-300).exp2();
    let dual_exp2_over = Dual::new(1100.0_f64, 1.0e-300).exp2();

    assert!(hd_exp2_over.value().is_infinite());
    assert_eq!(hd_exp2_over.eps1(), dual_exp2_over.tangent());
    assert_eq!(hd_exp2_over.eps2(), dual_exp2_over.tangent());
    assert!(hd_exp2_over.eps12().is_finite() && hd_exp2_over.eps12() > 0.0);

    // f32 underflow and overflow recovery parity (e^-110 underflows f32 to 0; e^110 overflows).
    let hd_f32_under = HyperDual::new(-110.0_f32, 1.0e35, 0.0, 1.0e35).exp();

    assert_eq!(hd_f32_under.value(), 0.0);
    assert!(hd_f32_under.eps1().is_finite() && hd_f32_under.eps1() > 0.0);
    assert!(hd_f32_under.eps12().is_finite() && hd_f32_under.eps12() > 0.0);

    let hd_f32_over = HyperDual::new(110.0_f32, 1.0e-35, 0.0, 1.0e-35).exp();

    assert!(hd_f32_over.value().is_infinite());
    assert!(hd_f32_over.eps1().is_finite() && hd_f32_over.eps1() > 0.0);
    assert!(hd_f32_over.eps12().is_finite() && hd_f32_over.eps12() > 0.0);
}

#[test]
fn dual_jet_hyper_dual_three_way_agreement_across_elementary_compositions() {
    fn composite_1<T: Elementary + Copy>(x: T, y: T, z: T) -> T {
        let a = (x * y + T::ONE).sin().exp_m1();
        let b = (y * y + T::ONE).ln_1p() * z.cos().exp2();
        let c = (x.atan() + z.asinh()).tanh() / (y.cosh() + T::ONE);

        a.mul_add(b, c)
    }

    fn composite_2<T: Elementary + Copy>(x: T, y: T, z: T) -> T {
        // Inputs chosen inside valid domains: |x| < 0.8, y > 1.5, z > 0.3.
        let p = x.asin() + x.acos() * x.atanh();
        let q = y.acosh().sqrt() + y.cbrt().recip();
        let r = z.log2() + z.log10() + z.log(T::ONE.real() + T::ONE.real() + T::ONE.real());

        p + q.powi(2) - r.powf(T::ONE.real() + T::ONE.real()) + (x * z).tan()
    }

    fn check<F: Float>(tol: F) {
        let points = [
            [F::from_f64(0.35), F::from_f64(2.1), F::from_f64(0.75)],
            [F::from_f64(-0.45), F::from_f64(1.8), F::from_f64(1.25)],
            [F::from_f64(0.15), F::from_f64(3.2), F::from_f64(0.45)],
        ];

        for p in points {
            // Check both composite functions across Dual, Jet, and HyperDual.
            for kind in 0..2 {
                let eval_dual = |v: [Dual<F>; 3]| {
                    if kind == 0 {
                        composite_1(v[0], v[1], v[2])
                    } else {
                        composite_2(v[0], v[1], v[2])
                    }
                };
                let eval_jet = |v: [Jet<F, 3>; 3]| {
                    if kind == 0 {
                        composite_1(v[0], v[1], v[2])
                    } else {
                        composite_2(v[0], v[1], v[2])
                    }
                };
                let eval_hd = |v: [HyperDual<F>; 3]| {
                    if kind == 0 {
                        composite_1(v[0], v[1], v[2])
                    } else {
                        composite_2(v[0], v[1], v[2])
                    }
                };

                let (val_j, grad_j) = gradient(eval_jet, p);
                let (val_h, grad_h, _) = hessian_forward(eval_hd, p);

                assert!(
                    (val_j - val_h).abs() <= tol * (F::ONE + val_j.abs()),
                    "primal mismatch kind={kind}"
                );

                for i in 0..3 {
                    let dual_seeds = core::array::from_fn(|k| {
                        if k == i {
                            Dual::variable(p[k])
                        } else {
                            Dual::constant(p[k])
                        }
                    });
                    let hd_seeds = core::array::from_fn(|k| {
                        if k == i {
                            HyperDual::variable(p[k])
                        } else {
                            HyperDual::constant(p[k])
                        }
                    });

                    let d_out = eval_dual(dual_seeds);
                    let h_out = eval_hd(hd_seeds);

                    assert!((d_out.value() - val_j).abs() <= tol * (F::ONE + val_j.abs()));
                    assert!(
                        (d_out.tangent() - grad_j[i]).abs() <= tol * (F::ONE + grad_j[i].abs()),
                        "dual vs jet kind={kind} i={i}"
                    );
                    assert!(
                        (grad_h[i] - grad_j[i]).abs() <= tol * (F::ONE + grad_j[i].abs()),
                        "hyper_dual vs jet kind={kind} i={i}"
                    );
                    assert!(
                        (h_out.eps1() - h_out.eps2()).abs() <= tol * (F::ONE + h_out.eps1().abs()),
                        "hyper_dual eps1 != eps2 kind={kind} i={i}"
                    );
                }
            }
        }
    }

    check::<f64>(1e-13);
    check::<f32>(1e-4);
}

#[test]
fn nan_propagation_across_dual_jet_and_hyper_dual() {
    // NaN primal propagates through arithmetic and elementary functions.
    let d_nan = Dual::variable(f64::NAN);
    let j_nan = Jet::<f64, 2>::variable(f64::NAN, 0);
    let h_nan = HyperDual::variable(f64::NAN);

    assert!(d_nan.sin().value().is_nan() && d_nan.sin().tangent().is_nan());
    assert!(d_nan.exp().value().is_nan() && d_nan.exp().tangent().is_nan());
    assert!((d_nan * Dual::<f64>::variable(2.0)).value().is_nan());
    assert!((d_nan / Dual::<f64>::variable(2.0)).tangent().is_nan());

    assert!(j_nan.sin().value().is_nan() && j_nan.sin().partials()[0].is_nan());
    assert!(j_nan.exp().value().is_nan() && j_nan.exp().partials()[0].is_nan());
    assert!((j_nan * Jet::constant(2.0)).partials()[0].is_nan());

    assert!(h_nan.sin().value().is_nan() && h_nan.sin().eps12().is_nan());
    assert!(h_nan.exp().value().is_nan() && h_nan.exp().eps1().is_nan());
    assert!(h_nan.exp().eps12().is_nan());
    assert!(h_nan.exp2().eps12().is_nan());
    assert!(h_nan.exp_m1().eps12().is_nan());

    // Finite primal with NaN derivative components propagates NaN to derivatives.
    let d_nan_t = Dual::new(1.5_f64, f64::NAN);

    assert!(d_nan_t.exp().tangent().is_nan());
    assert!(d_nan_t.sin().tangent().is_nan());
    assert!((d_nan_t + Dual::<f64>::variable(1.0)).tangent().is_nan());

    let j_nan_p = Jet::new(1.5_f64, [f64::NAN, 1.0]);

    assert!(j_nan_p.exp().partials()[0].is_nan());
    assert!(j_nan_p.exp().partials()[1].is_finite());

    let h_nan_e1 = HyperDual::new(1.5_f64, f64::NAN, 1.0, 0.0);
    let h_nan_e12 = HyperDual::new(1.5_f64, 1.0, 1.0, f64::NAN);

    assert!(h_nan_e1.exp().eps1().is_nan());
    assert!(h_nan_e1.exp().eps2().is_finite());
    assert!(h_nan_e1.exp().eps12().is_nan());
    assert!(h_nan_e12.exp().eps1().is_finite());
    assert!(h_nan_e12.exp().eps12().is_nan());

    // Domain errors produce NaN across all three AD types without panicking.
    for (v, d_bad, j_bad, h_bad) in [
        (
            "sqrt(-1)",
            Dual::variable(-1.0_f64).sqrt(),
            Jet::<f64, 1>::variable(-1.0_f64, 0).sqrt(),
            HyperDual::variable(-1.0_f64).sqrt(),
        ),
        (
            "ln(-1)",
            Dual::variable(-1.0_f64).ln(),
            Jet::<f64, 1>::variable(-1.0_f64, 0).ln(),
            HyperDual::variable(-1.0_f64).ln(),
        ),
        (
            "asin(2)",
            Dual::variable(2.0_f64).asin(),
            Jet::<f64, 1>::variable(2.0_f64, 0).asin(),
            HyperDual::variable(2.0_f64).asin(),
        ),
        (
            "acosh(0.5)",
            Dual::variable(0.5_f64).acosh(),
            Jet::<f64, 1>::variable(0.5_f64, 0).acosh(),
            HyperDual::variable(0.5_f64).acosh(),
        ),
        (
            "atanh(2)",
            Dual::variable(2.0_f64).atanh(),
            Jet::<f64, 1>::variable(2.0_f64, 0).atanh(),
            HyperDual::variable(2.0_f64).atanh(),
        ),
    ] {
        assert!(d_bad.value().is_nan(), "{v} dual value");
        assert!(j_bad.value().is_nan(), "{v} jet value");
        assert!(h_bad.value().is_nan(), "{v} hyper_dual value");
    }

    // 0 / 0 produces NaN everywhere.
    let d_zero_div = Dual::<f64>::ZERO / Dual::<f64>::ZERO;
    let j_zero_div = Jet::<f64, 2>::ZERO / Jet::ZERO;
    let h_zero_div = HyperDual::<f64>::ZERO / HyperDual::ZERO;

    assert!(d_zero_div.value().is_nan() && d_zero_div.tangent().is_nan());
    assert!(j_zero_div.value().is_nan() && j_zero_div.partials()[0].is_nan());
    assert!(h_zero_div.value().is_nan() && h_zero_div.eps12().is_nan());
}

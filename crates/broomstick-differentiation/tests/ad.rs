//! Integration tests for forward-mode, reverse-mode, and sparse automatic differentiation.

use core::ops::{Add, Div, Mul, Sub};

use broomstick_core::{Elementary, Float, One, Zero};
use broomstick_differentiation::{
    Dual, HyperDual, Jet, derivative, gradient, hessian_forward, jacobian_forward,
    second_derivative,
};
#[cfg(feature = "alloc")]
use broomstick_differentiation::{
    Error, central, gradient_into, hessian_forward_into, jacobian, jacobian_forward_into,
    jacobian_into, optimal_step_central,
};
#[cfg(feature = "alloc")]
use broomstick_views::{MatrixView, MatrixViewMut};

#[derive(Clone, Copy, Debug, PartialEq)]
struct Meters(f64);

#[derive(Clone, Copy, Debug, PartialEq)]
struct Seconds(f64);

#[derive(Clone, Copy, Debug, PartialEq)]
struct MetersPerSecond(f64);

#[derive(Clone, Copy, Debug, PartialEq)]
struct MetersPerSecondSq(f64);

#[derive(Clone, Copy, Debug, PartialEq)]
struct Hertz(f64);

impl Add for Meters {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }
}

impl Add for MetersPerSecond {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }
}

impl Sub for MetersPerSecondSq {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0)
    }
}

impl Mul<Seconds> for MetersPerSecond {
    type Output = Meters;

    fn mul(self, rhs: Seconds) -> Meters {
        Meters(self.0 * rhs.0)
    }
}

impl Mul<f64> for Meters {
    type Output = Meters;

    fn mul(self, rhs: f64) -> Meters {
        Meters(self.0 * rhs)
    }
}

impl Div<Seconds> for Meters {
    type Output = MetersPerSecond;

    fn div(self, rhs: Seconds) -> MetersPerSecond {
        MetersPerSecond(self.0 / rhs.0)
    }
}

impl Div<Seconds> for MetersPerSecond {
    type Output = MetersPerSecondSq;

    fn div(self, rhs: Seconds) -> MetersPerSecondSq {
        MetersPerSecondSq(self.0 / rhs.0)
    }
}

impl Div<Seconds> for f64 {
    type Output = Hertz;

    fn div(self, rhs: Seconds) -> Hertz {
        Hertz(self / rhs.0)
    }
}

impl Mul<Hertz> for MetersPerSecond {
    type Output = MetersPerSecondSq;

    fn mul(self, rhs: Hertz) -> MetersPerSecondSq {
        MetersPerSecondSq(self.0 * rhs.0)
    }
}

#[test]
fn dual_mixed_value_and_tangent_types_work_for_mul_and_div() {
    let distance = Dual::new(Meters(10.0), MetersPerSecond(3.0));
    let time = Dual::new(Seconds(2.0), 1.0_f64);

    // d/dt (distance / time) = (3*2 - 10*1) / 4 = -1 m/s^2
    let speed: Dual<MetersPerSecond, MetersPerSecondSq> = distance / time;

    assert_eq!(speed.value(), MetersPerSecond(5.0));
    assert_eq!(speed.tangent(), MetersPerSecondSq(-1.0));

    // d/dt (speed_const * time) via mixed Mul
    let v = Dual::new(MetersPerSecond(4.0), MetersPerSecond(0.0));
    let d_prod: Dual<Meters, Meters> = v * Dual::new(Seconds(3.0), Seconds(1.0));

    assert_eq!(d_prod.into_parts(), (Meters(12.0), Meters(4.0)));

    let mapped = distance.map(|m| m.0 * 2.0, |vel| vel.0 + 1.0);

    assert_eq!(mapped, Dual::new(20.0, 4.0));
}

#[test]
fn dual_elementary_derivatives_match_analytical_formulas_in_f32_and_f64() {
    fn poly_trig<T: Elementary>(t: T) -> T {
        (t * t + T::ONE).sin().exp()
    }

    fn check<F: Float>(tol: F) {
        let near = |a: F, b: F, name: &str| {
            assert!(
                (a - b).abs() <= tol * (F::ONE + b.abs()),
                "{name}: got {}, expected {}",
                a.to_f64(),
                b.to_f64()
            );
        };

        let x0 = F::from_f64(0.6);
        let x = Dual::variable(x0);
        let y0 = F::from_f64(1.3);
        let y = Dual::new(y0, F::from_f64(2.0));

        near(x.abs().tangent(), F::ONE, "abs(+)");
        near(Dual::variable(-x0).abs().tangent(), -F::ONE, "abs(-x0)");
        near((-x).abs().tangent(), F::ONE, "abs(-x)");
        near(x.recip().tangent(), -F::ONE / (x0 * x0), "recip");
        near(x.sqrt().tangent(), F::from_f64(0.5) / x0.sqrt(), "sqrt");
        near(
            x.cbrt().tangent(),
            F::ONE / (F::from_f64(3.0) * x0.cbrt() * x0.cbrt()),
            "cbrt",
        );
        near(x.exp().tangent(), x0.exp(), "exp");
        near(x.exp2().tangent(), x0.exp2() * F::LN_2, "exp2");
        near(x.exp_m1().tangent(), x0.exp(), "exp_m1");
        near(x.ln().tangent(), F::ONE / x0, "ln");
        near(x.ln_1p().tangent(), F::ONE / (F::ONE + x0), "ln_1p");
        near(x.log2().tangent(), F::ONE / (x0 * F::LN_2), "log2");
        near(x.log10().tangent(), F::ONE / (x0 * F::LN_10), "log10");

        let (s, c) = x.sin_cos();

        near(s.tangent(), x0.cos(), "sin");
        near(c.tangent(), -x0.sin(), "cos");
        near(x.tan().tangent(), F::ONE / (x0.cos() * x0.cos()), "tan");
        near(
            x.asin().tangent(),
            F::ONE / (F::ONE - x0 * x0).sqrt(),
            "asin",
        );
        near(
            x.acos().tangent(),
            -F::ONE / (F::ONE - x0 * x0).sqrt(),
            "acos",
        );
        near(x.atan().tangent(), F::ONE / (F::ONE + x0 * x0), "atan");

        // atan2(y, x) where dy=2, dx=1: (x*2 - y*1) / (x^2 + y^2)
        let a2 = y.atan2(x);

        near(
            a2.tangent(),
            (x0 * F::from_f64(2.0) - y0) / (x0 * x0 + y0 * y0),
            "atan2",
        );

        near(x.sinh().tangent(), x0.cosh(), "sinh");
        near(x.cosh().tangent(), x0.sinh(), "cosh");
        near(x.tanh().tangent(), F::ONE / (x0.cosh() * x0.cosh()), "tanh");
        near(
            x.asinh().tangent(),
            F::ONE / (F::ONE + x0 * x0).sqrt(),
            "asinh",
        );

        let z = Dual::variable(F::from_f64(2.5));

        near(
            z.acosh().tangent(),
            F::ONE / (F::from_f64(2.5) * F::from_f64(2.5) - F::ONE).sqrt(),
            "acosh",
        );
        near(x.atanh().tangent(), F::ONE / (F::ONE - x0 * x0), "atanh");

        // powi (positive, zero, negative)
        near(x.powi(0).tangent(), F::ZERO, "powi(0)");
        near(x.powi(3).tangent(), F::from_f64(3.0) * x0 * x0, "powi(3)");
        near(
            x.powi(-2).tangent(),
            F::from_f64(-2.0) * Elementary::powi(x0, -3),
            "powi(-2)",
        );

        // powf: d/dx (x^x) = x^x * (1 + ln(x))
        let xx = x.powf(x);

        near(xx.tangent(), x0.powf(x0) * (F::ONE + x0.ln()), "powf(x, x)");

        // Constant exponent at 0 must not produce NaN
        let z0 = Dual::variable(F::ZERO).powf(Dual::constant(F::from_f64(2.0)));

        assert_eq!(z0, Dual::new(F::ZERO, F::ZERO));

        // hypot(x, y): (x*dx + y*dy) / hypot(x, y)
        let hyp = x.hypot(y);

        near(
            hyp.tangent(),
            (x0 + y0 * F::from_f64(2.0)) / x0.hypot(y0),
            "hypot",
        );

        // mul_add: d/dt (x * y + x) = dx*y + x*dy + dx = y + 2x + 1
        let ma = x.mul_add(y, x);

        near(ma.tangent(), y0 + F::from_f64(2.0) * x0 + F::ONE, "mul_add");

        // Chain rule through generic Elementary function
        let r = poly_trig(x);
        let expected_val = (x0 * x0 + F::ONE).sin().exp();
        let expected_der = expected_val * (x0 * x0 + F::ONE).cos() * F::from_f64(2.0) * x0;

        near(r.value(), expected_val, "chain val");
        near(r.tangent(), expected_der, "chain deriv");
    }

    check::<f64>(1e-13);
    check::<f32>(1e-5);
}

#[test]
fn dual_display_identities_and_scalar_ops() {
    let x = Dual::variable(3.0_f64);
    let y = 2.0 * x * x - 5.0 * x + 1.0;

    assert_eq!(y, Dual::new(4.0, 7.0));
    assert_eq!(format!("{}", Dual::new(1.5_f64, 2.5)), "1.5 + 2.5ε");
    assert!(Dual::<f64>::ZERO.is_zero());
    assert!(Dual::<f64>::ONE.is_one());
    assert_eq!(derivative(|t| t.powi(3) - 2.0 * t, 2.0_f64), (4.0, 10.0));

    let inv = 6.0 / Dual::variable(3.0_f64);

    assert!((inv.value() - 2.0).abs() <= 1e-15);
    assert!((inv.tangent() - (-2.0 / 3.0)).abs() <= 1e-15);
}

#[test]
fn dual_overflow_and_underflow_tangent_recovery() {
    let huge = 1.0e200_f64;
    let a = Dual::new(huge, huge);
    let b = Dual::new(1.0e200_f64, -1.0e200_f64);

    let p = a.mul_recovered(b);

    assert_eq!(p.tangent(), 0.0);

    let q = Dual::new(huge, 1.0e200).div_recovered(Dual::new(huge, 1.0e200));

    assert_eq!(q.value(), 1.0);
    assert_eq!(q.tangent(), 0.0);

    // exp(-800) underflows primal to 0, yet exp(-800) * 1e300 is finite & nonzero.
    let tiny_exp = Dual::new(-800.0_f64, 1.0e300).exp();

    assert_eq!(tiny_exp.value(), 0.0);
    assert!(tiny_exp.tangent().is_finite() && tiny_exp.tangent() > 0.0);

    // exp(800) overflows primal to inf, yet exp(800) * 1e-300 is finite & nonzero.
    let huge_exp = Dual::new(800.0_f64, 1.0e-300).exp();

    assert!(huge_exp.value().is_infinite());
    assert!(huge_exp.tangent().is_finite() && huge_exp.tangent() > 0.0);
}

#[test]
fn jet_gradient_and_jacobian_match_analytical_derivatives_in_f32_and_f64() {
    // f(x, y, z) = x^2 * sin(y) + exp(y * z) - ln(x + 2)
    let (val, grad) = gradient(
        |[x, y, z]: [Jet<f64, 3>; 3]| x.powi(2) * y.sin() + (y * z).exp() - (x + 2.0).ln(),
        [1.5_f64, 0.7, -0.4],
    );

    let (x, y, z) = (1.5_f64, 0.7_f64, -0.4_f64);
    let expected_val = x * x * y.sin() + (y * z).exp() - (x + 2.0).ln();
    let expected_grad = [
        2.0 * x * y.sin() - 1.0 / (x + 2.0),
        x * x * y.cos() + z * (y * z).exp(),
        y * (y * z).exp(),
    ];

    assert!((val - expected_val).abs() <= 1e-14);

    for i in 0..3 {
        assert!((grad[i] - expected_grad[i]).abs() <= 1e-14);
    }

    // Vector map R^2 -> R^3 in f64: [hypot(x, y), atan2(y, x), x^y]
    let (vals, jac) = jacobian_forward(
        |[x, y]: [Jet<f64, 2>; 2]| [x.hypot(y), y.atan2(x), x.powf(y)],
        [3.0_f64, 4.0],
    );

    assert!((vals[0] - 5.0).abs() <= 1e-15);
    assert!((vals[1] - 4.0_f64.atan2(3.0)).abs() <= 1e-15);
    assert!((vals[2] - 81.0).abs() <= 1e-13);

    // Analytical Jacobian at (3, 4):
    // row 0: [3/5, 4/5]
    // row 1: [-4/25, 3/25]
    // row 2: [4 * 3^3 = 108, 81 * ln(3)]
    let expected_jac = [
        [0.6, 0.8],
        [-4.0 / 25.0, 3.0 / 25.0],
        [108.0, 81.0 * 3.0_f64.ln()],
    ];

    for i in 0..3 {
        for j in 0..2 {
            assert!(
                (jac[i][j] - expected_jac[i][j]).abs() <= 1e-12,
                "J[{i}][{j}]: got {}, expected {}",
                jac[i][j],
                expected_jac[i][j]
            );
        }
    }

    // f32 Rosenbrock gradient: f(x, y) = (1 - x)^2 + 100*(y - x^2)^2
    let (rval, rgrad) = gradient(
        |[x, y]: [Jet<f32, 2>; 2]| {
            let a = 1.0_f32 - x;
            let b = y - x * x;
            a * a + 100.0_f32 * b * b
        },
        [1.2_f32, 1.5],
    );
    let (rx, ry) = (1.2_f32, 1.5_f32);
    let exp_rval = (1.0 - rx).powi(2) + 100.0 * (ry - rx * rx).powi(2);
    let exp_dx = -2.0 * (1.0 - rx) - 400.0 * rx * (ry - rx * rx);
    let exp_dy = 200.0 * (ry - rx * rx);

    assert!((rval - exp_rval).abs() <= 1e-5);
    assert!((rgrad[0] - exp_dx).abs() <= 1e-4);
    assert!((rgrad[1] - exp_dy).abs() <= 1e-4);
}

#[test]
fn jet_elementary_assign_and_scalar_ops() {
    fn generic_fn<T: Elementary>(x: T) -> T {
        x.tanh() + x.exp_m1().ln_1p()
    }

    let mut a = Jet::<f64, 2>::variable(2.0, 0);
    let b = Jet::<f64, 2>::variable(3.0, 1);

    a += 1.0;
    a *= 2.0; // 2*(x + 1) => val=6, partials=[2, 0]
    a -= b; // 2*(x + 1) - y => val=3, partials=[2, -1]

    assert_eq!(a.value(), 3.0);
    assert_eq!(*a.partials(), [2.0, -1.0]);

    let inv = 6.0 / a; // 6 / (2x + 2 - y) => val=2, partials=[-2*(2/3), -2*(-1/3)]

    assert!((inv.value() - 2.0).abs() <= 1e-15);
    assert!((inv.partials()[0] - (-4.0 / 3.0)).abs() <= 1e-15);
    assert!((inv.partials()[1] - (2.0 / 3.0)).abs() <= 1e-15);

    // Generic Elementary compatibility: exp_m1(x).ln_1p() == x, so derivative is sech^2(0.5) + 1.
    let g = generic_fn(Jet::<f64, 1>::variable(0.5, 0));
    let expected_d = 1.0 / (0.5_f64.cosh().powi(2)) + 1.0;

    assert!((g.partials()[0] - expected_d).abs() <= 1e-14);
}

#[test]
fn jet_overflow_and_underflow_recovery() {
    let huge = 1.0e200_f64;
    let a = Jet::new(huge, [huge, 1.0]);
    let b = Jet::new(huge, [-huge, 0.0]);

    let prod = a * b;

    assert_eq!(prod.partials()[0], 0.0);

    let quot = Jet::new(huge, [huge, 0.0]) / Jet::new(huge, [huge, 0.0]);

    assert_eq!(quot.value(), 1.0);
    assert_eq!(quot.partials()[0], 0.0);

    let tiny_exp = Jet::new(-800.0_f64, [1.0e300, 0.0]).exp();

    assert_eq!(tiny_exp.value(), 0.0);
    assert!(tiny_exp.partials()[0].is_finite() && tiny_exp.partials()[0] > 0.0);
}

#[test]
fn hyper_dual_elementary_second_derivatives_match_analytic_formulas_in_f32_and_f64() {
    fn check<F: Float>(tol: F) {
        let near = |a: F, b: F, name: &str| {
            assert!(
                (a - b).abs() <= tol * (F::ONE + b.abs()),
                "{name}: got {}, expected {}",
                a.to_f64(),
                b.to_f64()
            );
        };

        let x0 = F::from_f64(0.6);
        let y0 = F::from_f64(1.3);
        let two = F::from_f64(2.0);
        let three = F::from_f64(3.0);

        // abs
        let (v, d1, d2) = second_derivative(HyperDual::abs, -x0);
        near(v, x0, "abs v");
        near(d1, -F::ONE, "abs d1");
        near(d2, F::ZERO, "abs d2");

        // recip: 1/x -> -1/x^2, 2/x^3
        let (_, d1, d2) = second_derivative(HyperDual::recip, x0);
        near(d1, -F::ONE / (x0 * x0), "recip d1");
        near(d2, two / (x0 * x0 * x0), "recip d2");

        // sqrt: x^(1/2) -> 1/(2*sqrt(x)), -1/(4*x^(3/2))
        let (_, d1, d2) = second_derivative(HyperDual::sqrt, x0);
        near(d1, F::from_f64(0.5) / x0.sqrt(), "sqrt d1");
        near(d2, -F::from_f64(0.25) / (x0 * x0.sqrt()), "sqrt d2");

        // cbrt: x^(1/3) -> (1/3)x^(-2/3), -(2/9)x^(-5/3)
        let (_, d1, d2) = second_derivative(HyperDual::cbrt, x0);
        let r = x0.cbrt();
        near(d1, F::ONE / (three * r * r), "cbrt d1");
        near(d2, -two / (F::from_f64(9.0) * x0 * r * r), "cbrt d2");

        // exp, exp2, exp_m1
        let (_, d1, d2) = second_derivative(HyperDual::exp, x0);
        near(d1, x0.exp(), "exp d1");
        near(d2, x0.exp(), "exp d2");

        let (_, d1, d2) = second_derivative(HyperDual::exp2, x0);
        near(d1, x0.exp2() * F::LN_2, "exp2 d1");
        near(d2, x0.exp2() * F::LN_2 * F::LN_2, "exp2 d2");

        let (v, d1, d2) = second_derivative(HyperDual::exp_m1, x0);
        near(v, x0.exp_m1(), "exp_m1 v");
        near(d1, x0.exp(), "exp_m1 d1");
        near(d2, x0.exp(), "exp_m1 d2");

        // ln, ln_1p, log2, log10, log
        let (_, d1, d2) = second_derivative(HyperDual::ln, x0);
        near(d1, F::ONE / x0, "ln d1");
        near(d2, -F::ONE / (x0 * x0), "ln d2");

        let (_, d1, d2) = second_derivative(HyperDual::ln_1p, x0);
        let w = F::ONE + x0;
        near(d1, F::ONE / w, "ln_1p d1");
        near(d2, -F::ONE / (w * w), "ln_1p d2");

        let (_, d1, d2) = second_derivative(HyperDual::log2, x0);
        near(d1, F::ONE / (x0 * F::LN_2), "log2 d1");
        near(d2, -F::ONE / (x0 * x0 * F::LN_2), "log2 d2");

        let (_, d1, d2) = second_derivative(HyperDual::log10, x0);
        near(d1, F::ONE / (x0 * F::LN_10), "log10 d1");
        near(d2, -F::ONE / (x0 * x0 * F::LN_10), "log10 d2");

        let (_, d1, d2) = second_derivative(|t| t.log(three), x0);
        near(d1, F::ONE / (x0 * three.ln()), "log d1");
        near(d2, -F::ONE / (x0 * x0 * three.ln()), "log d2");

        // sin, cos, tan
        let (_, d1, d2) = second_derivative(HyperDual::sin, x0);
        near(d1, x0.cos(), "sin d1");
        near(d2, -x0.sin(), "sin d2");

        let (_, d1, d2) = second_derivative(HyperDual::cos, x0);
        near(d1, -x0.sin(), "cos d1");
        near(d2, -x0.cos(), "cos d2");

        let (_, d1, d2) = second_derivative(HyperDual::tan, x0);
        let sec2 = F::ONE / (x0.cos() * x0.cos());
        near(d1, sec2, "tan d1");
        near(d2, two * x0.tan() * sec2, "tan d2");

        // asin, acos, atan
        let u = F::ONE - x0 * x0;
        let (_, d1, d2) = second_derivative(HyperDual::asin, x0);
        near(d1, F::ONE / u.sqrt(), "asin d1");
        near(d2, x0 / (u * u.sqrt()), "asin d2");

        let (_, d1, d2) = second_derivative(HyperDual::acos, x0);
        near(d1, -F::ONE / u.sqrt(), "acos d1");
        near(d2, -x0 / (u * u.sqrt()), "acos d2");

        let q = F::ONE + x0 * x0;
        let (_, d1, d2) = second_derivative(HyperDual::atan, x0);
        near(d1, F::ONE / q, "atan d1");
        near(d2, -two * x0 / (q * q), "atan d2");

        // sinh, cosh, tanh
        let (_, d1, d2) = second_derivative(HyperDual::sinh, x0);
        near(d1, x0.cosh(), "sinh d1");
        near(d2, x0.sinh(), "sinh d2");

        let (_, d1, d2) = second_derivative(HyperDual::cosh, x0);
        near(d1, x0.sinh(), "cosh d1");
        near(d2, x0.cosh(), "cosh d2");

        let (_, d1, d2) = second_derivative(HyperDual::tanh, x0);
        let sech2 = F::ONE / (x0.cosh() * x0.cosh());
        near(d1, sech2, "tanh d1");
        near(d2, -two * x0.tanh() * sech2, "tanh d2");

        // asinh, acosh, atanh
        let (_, d1, d2) = second_derivative(HyperDual::asinh, x0);
        near(d1, F::ONE / q.sqrt(), "asinh d1");
        near(d2, -x0 / (q * q.sqrt()), "asinh d2");

        let z0 = F::from_f64(2.5);
        let zu = z0 * z0 - F::ONE;
        let (_, d1, d2) = second_derivative(HyperDual::acosh, z0);
        near(d1, F::ONE / zu.sqrt(), "acosh d1");
        near(d2, -z0 / (zu * zu.sqrt()), "acosh d2");

        let (_, d1, d2) = second_derivative(HyperDual::atanh, x0);
        near(d1, F::ONE / u, "atanh d1");
        near(d2, two * x0 / (u * u), "atanh d2");

        // powi & powf
        let (_, d1, d2) = second_derivative(|t| t.powi(4), x0);
        near(d1, F::from_f64(4.0) * x0 * x0 * x0, "powi(4) d1");
        near(d2, F::from_f64(12.0) * x0 * x0, "powi(4) d2");

        let (_, d1, d2) = second_derivative(|t| t.powi(-2), x0);
        near(
            d1,
            F::from_f64(-2.0) * Elementary::powi(x0, -3),
            "powi(-2) d1",
        );
        near(
            d2,
            F::from_f64(6.0) * Elementary::powi(x0, -4),
            "powi(-2) d2",
        );

        // x^2 at x = 0 must give exact (0, 0, 2)
        assert_eq!(
            second_derivative(|t| t.powi(2), F::ZERO),
            (F::ZERO, F::ZERO, two)
        );
        assert_eq!(
            second_derivative(|t| t.powf(HyperDual::constant(two)), F::ZERO),
            (F::ZERO, F::ZERO, two)
        );

        // d²/dx² (x^x) = x^x * ((1 + ln x)^2 + 1/x)
        let (_, d1, d2) = second_derivative(|t| t.powf(t), x0);
        let xx = x0.powf(x0);
        let s = F::ONE + x0.ln();
        near(d1, xx * s, "x^x d1");
        near(d2, xx * (s * s + F::ONE / x0), "x^x d2");

        // Binary hypot and atan2 Hessians at (x0, y0)
        let (_, g_hyp, h_hyp) = hessian_forward(|[x, y]| x.hypot(y), [x0, y0]);
        let r = x0.hypot(y0);
        let r3 = r * r * r;
        near(g_hyp[0], x0 / r, "hypot gx");
        near(g_hyp[1], y0 / r, "hypot gy");
        near(h_hyp[0][0], (y0 * y0) / r3, "hypot Hxx");
        near(h_hyp[0][1], -(x0 * y0) / r3, "hypot Hxy");
        near(h_hyp[1][0], -(x0 * y0) / r3, "hypot Hyx");
        near(h_hyp[1][1], (x0 * x0) / r3, "hypot Hyy");

        let (_, g_at2, h_at2) = hessian_forward(|[x, y]| y.atan2(x), [x0, y0]);
        let r2 = x0 * x0 + y0 * y0;
        let r4 = r2 * r2;
        near(g_at2[0], -y0 / r2, "atan2 gx");
        near(g_at2[1], x0 / r2, "atan2 gy");
        near(h_at2[0][0], two * x0 * y0 / r4, "atan2 Hxx");
        near(h_at2[0][1], (y0 * y0 - x0 * x0) / r4, "atan2 Hxy");
        near(h_at2[1][0], (y0 * y0 - x0 * x0) / r4, "atan2 Hyx");
        near(h_at2[1][1], -two * x0 * y0 / r4, "atan2 Hyy");
    }

    check::<f64>(1e-12);
    check::<f32>(1e-4);
}

#[test]
fn hyper_dual_hessian_forward_matches_rosenbrock_and_mixed_transcendentals() {
    // Rosenbrock: f(x, y) = (1 - x)^2 + 100 * (y - x^2)^2
    let (x, y) = (1.2_f64, 1.5_f64);
    let (val, grad, hess) = hessian_forward(
        |[a, b]: [HyperDual<f64>; 2]| {
            let t1 = 1.0 - a;
            let t2 = b - a * a;
            t1 * t1 + 100.0 * t2 * t2
        },
        [x, y],
    );

    let expected_val = (1.0 - x).powi(2) + 100.0 * (y - x * x).powi(2);
    let expected_grad = [
        -2.0 * (1.0 - x) - 400.0 * x * (y - x * x),
        200.0 * (y - x * x),
    ];
    let expected_hess = [
        [2.0 - 400.0 * y + 1200.0 * x * x, -400.0 * x],
        [-400.0 * x, 200.0],
    ];

    assert!((val - expected_val).abs() <= 1e-13);

    for i in 0..2 {
        assert!((grad[i] - expected_grad[i]).abs() <= 1e-12);

        for j in 0..2 {
            assert!((hess[i][j] - expected_hess[i][j]).abs() <= 1e-11);
        }
    }

    // 3D non-separable function: f(x, y, z) = exp(x * y) * sin(z) + x^y / (1 + z^2)
    let p = [1.4_f64, 0.8, -0.5];
    let (_, _, h3) = hessian_forward(
        |[a, b, c]: [HyperDual<f64>; 3]| (a * b).exp() * c.sin() + a.powf(b) / (1.0 + c * c),
        p,
    );

    for i in 0..3 {
        for j in 0..3 {
            assert_eq!(h3[i][j], h3[j][i]);
        }
    }

    let (px, py, pz) = (p[0], p[1], p[2]);
    let expected_hxy = (px * py).exp() * (1.0 + px * py) * pz.sin()
        + px.powf(py - 1.0) * (1.0 + py * px.ln()) / (1.0 + pz * pz);

    assert!((h3[0][1] - expected_hxy).abs() <= 1e-12);

    // Zero-dimensional edge case
    let (z_val, z_grad, z_hess) = hessian_forward(|_: [HyperDual<f64>; 0]| 3.5.into(), []);

    assert_eq!(z_val, 3.5);
    assert_eq!(z_grad, [0.0; 0]);
    assert_eq!(z_hess, [[0.0; 0]; 0]);
}

#[test]
fn hyper_dual_display_identities_generic_elementary_and_scalar_ops() {
    fn composite<T: Elementary>(x: T) -> T {
        (x * x + T::ONE).sin().exp()
    }

    let h = HyperDual::new(1.5_f64, 2.0, -3.0, 4.0);

    assert_eq!(format!("{h}"), "1.5 + 2ε₁ + -3ε₂ + 4ε₁ε₂");
    assert!(HyperDual::<f64>::ZERO.is_zero());
    assert!(HyperDual::<f64>::ONE.is_one());

    // Left scalar division: d/dx (6 / x) = -6/x^2, d²/dx² = 12/x^3
    let inv = 6.0 / HyperDual::variable(2.0_f64);

    assert!((inv.value() - 3.0).abs() <= 1e-15);
    assert!((inv.eps1() - (-1.5)).abs() <= 1e-15);
    assert!((inv.eps12() - 1.5).abs() <= 1e-15);

    // Generic Elementary compatibility at x = 0.5
    let x0 = 0.5_f64;
    let out = composite(HyperDual::variable(x0));
    let u = x0 * x0 + 1.0;
    let f = u.sin().exp();
    let fp = f * u.cos() * 2.0 * x0;
    let fpp = fp * u.cos() * 2.0 * x0 + f * (-u.sin() * 4.0 * x0 * x0 + u.cos() * 2.0);

    assert!((out.value() - f).abs() <= 1e-14);
    assert!((out.eps1() - fp).abs() <= 1e-13);
    assert!((out.eps12() - fpp).abs() <= 1e-12);
}

#[cfg(feature = "serde")]
#[test]
fn ad_types_serde_roundtrip() {
    let d = Dual::new(3.25_f64, -1.5_f64);
    let d_back: Dual<f64> = serde_json::from_str(&serde_json::to_string(&d).unwrap()).unwrap();

    assert_eq!(d_back, d);

    let j = Jet::new(1.25_f64, [0.5, -2.0, 3.0]);
    let j_back: Jet<f64, 3> = serde_json::from_str(&serde_json::to_string(&j).unwrap()).unwrap();

    assert_eq!(j_back, j);

    let h = HyperDual::new(1.25_f64, -0.5, 2.0, 3.75);
    let h_back: HyperDual<f64> = serde_json::from_str(&serde_json::to_string(&h).unwrap()).unwrap();

    assert_eq!(h_back, h);
}

#[cfg(feature = "alloc")]
#[test]
fn gradient_into_matches_jet_and_finite_differences_in_f32_and_f64() {
    fn scalar_5d<T: Elementary + Copy>(v: &[T]) -> T {
        let [a, b, c, d, e] = [v[0], v[1], v[2], v[3], v[4]];
        (a * b).sin() * (c * c + T::ONE).sqrt() + (d * e).exp() - (a * a + e * e + T::ONE).ln()
            + b * c.tanh()
    }

    fn check<F: Float>(ad_tol: F, fd_tol: F) {
        // n = 0
        let mut calls_0 = 0usize;
        let val0 = gradient_into(
            |v: &[Dual<F>]| {
                calls_0 += 1;
                assert!(v.is_empty());
                Dual::constant(F::from_f64(4.25))
            },
            &[],
            &mut [],
        )
        .unwrap();

        assert_eq!(calls_0, 1);
        assert_eq!(val0, F::from_f64(4.25));

        // n = 1
        let x1 = [F::from_f64(0.85)];
        let mut g1 = [F::ZERO; 1];
        let mut calls_1 = 0usize;

        let val1 = gradient_into(
            |v: &[Dual<F>]| {
                calls_1 += 1;
                (v[0] * v[0] + Dual::ONE).sin().exp()
            },
            &x1,
            &mut g1,
        )
        .unwrap();

        let (ref_v1, ref_d1) = derivative(|t| (t * t + Dual::ONE).sin().exp(), x1[0]);
        let fd_d1 = central(
            |t| (t * t + F::ONE).sin().exp(),
            x1[0],
            optimal_step_central(x1[0], F::ONE),
        )
        .unwrap();

        assert_eq!(calls_1, 1);
        assert!((val1 - ref_v1).abs() <= ad_tol * (F::ONE + ref_v1.abs()));
        assert!((g1[0] - ref_d1).abs() <= ad_tol * (F::ONE + ref_d1.abs()));
        assert!((g1[0] - fd_d1).abs() <= fd_tol * (F::ONE + ref_d1.abs()));

        // n = 5
        let x5 = [
            F::from_f64(0.7),
            F::from_f64(-0.4),
            F::from_f64(1.1),
            F::from_f64(0.5),
            F::from_f64(-0.8),
        ];
        let mut g5 = [F::ZERO; 5];
        let mut calls_5 = 0usize;

        let val5 = gradient_into(
            |v: &[Dual<F>]| {
                calls_5 += 1;
                scalar_5d(v)
            },
            &x5,
            &mut g5,
        )
        .unwrap();

        let (ref_val5, ref_grad5) = gradient(|v: [Jet<F, 5>; 5]| scalar_5d(&v), x5);
        let steps5 = x5.map(|xi| optimal_step_central(xi, F::ONE));
        let fd_jac5 = jacobian(|v: [F; 5]| [scalar_5d(&v)], x5, steps5).unwrap();

        assert_eq!(calls_5, 5);
        assert!((val5 - ref_val5).abs() <= ad_tol * (F::ONE + ref_val5.abs()));

        for i in 0..5 {
            assert!(
                (g5[i] - ref_grad5[i]).abs() <= ad_tol * (F::ONE + ref_grad5[i].abs()),
                "grad[{i}]: got {}, ref {}",
                g5[i].to_f64(),
                ref_grad5[i].to_f64()
            );
            assert!(
                (g5[i] - fd_jac5[0][i]).abs() <= fd_tol * (F::ONE + ref_grad5[i].abs()),
                "grad_fd[{i}]: got {}, fd {}",
                g5[i].to_f64(),
                fd_jac5[0][i].to_f64()
            );
        }
    }

    check::<f64>(1e-13, 1e-7);
    check::<f32>(1e-5, 5e-3);
}

#[cfg(feature = "alloc")]
#[test]
fn jacobian_forward_into_matches_jet_and_finite_differences_in_f32_and_f64() {
    fn eval_tall<T: Elementary + Copy>(v: &[T], out: &mut [T]) {
        let [a, b] = [v[0], v[1]];
        out[0] = a * b + a.sin();
        out[1] = (a - b).exp();
        out[2] = (a * a + b * b + T::ONE).sqrt();
        out[3] = a.atan() - (b * b + T::ONE).ln();
    }

    fn eval_wide<T: Elementary + Copy>(v: &[T], out: &mut [T]) {
        let [a, b, c, d, e] = [v[0], v[1], v[2], v[3], v[4]];
        out[0] = a * b.cos() + (c * d).exp() - e.tanh();
        out[1] = (a * a + d * d + T::ONE).ln() + b * e - c.powi(3);
    }

    fn check<F: Float>(ad_tol: F, fd_tol: F) {
        // Zero-dimension edge cases: 0x0, 3x0, 0x3.
        let mut empty = [F::ZERO; 0];
        let v00 = MatrixViewMut::from_col_major(&mut empty, 0, 0).unwrap();
        jacobian_forward_into(|_, _| unreachable!(), &[], v00).unwrap();

        let v30 = MatrixViewMut::from_col_major(&mut empty, 3, 0).unwrap();
        jacobian_forward_into(|_, _| unreachable!(), &[], v30).unwrap();

        let v03 = MatrixViewMut::from_row_major(&mut empty, 0, 3).unwrap();
        jacobian_forward_into(|_, _| unreachable!(), &[F::ONE; 3], v03).unwrap();

        // n = 1, m = 1
        let x1 = [F::from_f64(1.2)];
        let mut buf11 = [F::ZERO; 1];
        let v11 = MatrixViewMut::from_col_major(&mut buf11, 1, 1).unwrap();

        jacobian_forward_into(|v, out| out[0] = v[0].sinh() + v[0].powi(2), &x1, v11).unwrap();

        let (_, ref_d1) = derivative(|t| t.sinh() + t.powi(2), x1[0]);

        assert!((buf11[0] - ref_d1).abs() <= ad_tol * (F::ONE + ref_d1.abs()));

        // Tall M = 4 > N = 2, col-major and row-major
        let x2 = [F::from_f64(0.9), F::from_f64(-0.6)];
        let (_, ref_tall) = jacobian_forward(
            |v: [Jet<F, 2>; 2]| {
                let mut out = [Jet::ZERO; 4];
                eval_tall(&v, &mut out);
                out
            },
            x2,
        );

        let mut tall_col_buf = [F::ZERO; 8];
        let mut tall_row_buf = [F::ZERO; 8];
        let mut tall_fd_buf = [F::ZERO; 8];
        let mut calls_tall = 0usize;

        jacobian_forward_into(
            |v, out| {
                calls_tall += 1;
                // Accumulating into out verifies col_out is cleared between passes.
                let mut tmp = [Dual::ZERO; 4];
                eval_tall(v, &mut tmp);
                for i in 0..4 {
                    out[i] += tmp[i];
                }
            },
            &x2,
            MatrixViewMut::from_col_major(&mut tall_col_buf, 4, 2).unwrap(),
        )
        .unwrap();

        jacobian_forward_into(
            eval_tall,
            &x2,
            MatrixViewMut::from_row_major(&mut tall_row_buf, 4, 2).unwrap(),
        )
        .unwrap();

        let steps2 = x2.map(|xi| optimal_step_central(xi, F::ONE));

        jacobian_into(
            eval_tall,
            &x2,
            &steps2,
            MatrixViewMut::from_col_major(&mut tall_fd_buf, 4, 2).unwrap(),
        )
        .unwrap();

        assert_eq!(calls_tall, 2);

        let tall_col = MatrixView::from_col_major(&tall_col_buf, 4, 2).unwrap();
        let tall_row = MatrixView::from_row_major(&tall_row_buf, 4, 2).unwrap();
        let tall_fd = MatrixView::from_col_major(&tall_fd_buf, 4, 2).unwrap();

        for i in 0..4 {
            for j in 0..2 {
                assert_eq!(tall_col[(i, j)], tall_row[(i, j)]);
                assert!(
                    (tall_col[(i, j)] - ref_tall[i][j]).abs()
                        <= ad_tol * (F::ONE + ref_tall[i][j].abs())
                );
                assert!(
                    (tall_col[(i, j)] - tall_fd[(i, j)]).abs()
                        <= fd_tol * (F::ONE + ref_tall[i][j].abs())
                );
            }
        }

        // Wide M = 2 < N = 5, col-major and row-major
        let x5 = [
            F::from_f64(0.6),
            F::from_f64(-0.9),
            F::from_f64(0.4),
            F::from_f64(1.2),
            F::from_f64(-0.3),
        ];
        let (_, ref_wide) = jacobian_forward(
            |v: [Jet<F, 5>; 5]| {
                let mut out = [Jet::ZERO; 2];
                eval_wide(&v, &mut out);
                out
            },
            x5,
        );

        let mut wide_col_buf = [F::ZERO; 10];
        let mut wide_row_buf = [F::ZERO; 10];
        let mut calls_wide = 0usize;

        jacobian_forward_into(
            |v, out| {
                calls_wide += 1;
                eval_wide(v, out);
            },
            &x5,
            MatrixViewMut::from_col_major(&mut wide_col_buf, 2, 5).unwrap(),
        )
        .unwrap();

        jacobian_forward_into(
            eval_wide,
            &x5,
            MatrixViewMut::from_row_major(&mut wide_row_buf, 2, 5).unwrap(),
        )
        .unwrap();

        assert_eq!(calls_wide, 5);

        let wide_col = MatrixView::from_col_major(&wide_col_buf, 2, 5).unwrap();
        let wide_row = MatrixView::from_row_major(&wide_row_buf, 2, 5).unwrap();

        for i in 0..2 {
            for j in 0..5 {
                assert_eq!(wide_col[(i, j)], wide_row[(i, j)]);
                assert!(
                    (wide_col[(i, j)] - ref_wide[i][j]).abs()
                        <= ad_tol * (F::ONE + ref_wide[i][j].abs())
                );
            }
        }
    }

    check::<f64>(1e-13, 1e-7);
    check::<f32>(1e-5, 5e-3);
}

#[cfg(feature = "alloc")]
#[test]
fn hessian_forward_into_matches_hessian_forward_and_finite_differences_in_f32_and_f64() {
    fn scalar_5d<T: Elementary + Copy>(v: &[T]) -> T {
        let [a, b, c, d, e] = [v[0], v[1], v[2], v[3], v[4]];
        (a * b).exp() * c.cos() + (d * d + e * e + T::ONE).ln() * a + b * c * d - e.sin() * d
    }

    fn check<F: Float>(ad_tol: F, fd_tol: F) {
        // n = 0
        let mut empty = [F::ZERO; 0];
        let mut calls_0 = 0usize;
        let v0 = hessian_forward_into(
            |v: &[HyperDual<F>]| {
                calls_0 += 1;
                assert!(v.is_empty());
                HyperDual::constant(F::from_f64(-2.5))
            },
            &[],
            &mut [],
            MatrixViewMut::from_col_major(&mut empty, 0, 0).unwrap(),
        )
        .unwrap();

        assert_eq!(calls_0, 1);
        assert_eq!(v0, F::from_f64(-2.5));

        // n = 1
        let x1 = [F::from_f64(0.75)];
        let mut g1 = [F::ZERO; 1];
        let mut h1_buf = [F::ZERO; 1];
        let mut calls_1 = 0usize;

        let val1 = hessian_forward_into(
            |v: &[HyperDual<F>]| {
                calls_1 += 1;
                (v[0] * v[0] + HyperDual::ONE).ln() * v[0].cos()
            },
            &x1,
            &mut g1,
            MatrixViewMut::from_row_major(&mut h1_buf, 1, 1).unwrap(),
        )
        .unwrap();

        let (ref_v1, ref_d1, ref_d2) =
            second_derivative(|t| (t * t + HyperDual::ONE).ln() * t.cos(), x1[0]);

        assert_eq!(calls_1, 1);
        assert!((val1 - ref_v1).abs() <= ad_tol * (F::ONE + ref_v1.abs()));
        assert!((g1[0] - ref_d1).abs() <= ad_tol * (F::ONE + ref_d1.abs()));
        assert!((h1_buf[0] - ref_d2).abs() <= ad_tol * (F::ONE + ref_d2.abs()));

        // n = 5, col-major and row-major
        let x5 = [
            F::from_f64(0.5),
            F::from_f64(-0.6),
            F::from_f64(0.8),
            F::from_f64(-0.4),
            F::from_f64(0.9),
        ];
        let (ref_val, ref_grad, ref_hess) =
            hessian_forward(|v: [HyperDual<F>; 5]| scalar_5d(&v), x5);

        let mut g_col = [F::ZERO; 5];
        let mut h_col_buf = [F::ZERO; 25];
        let mut calls_5 = 0usize;

        let val_col = hessian_forward_into(
            |v: &[HyperDual<F>]| {
                calls_5 += 1;
                scalar_5d(v)
            },
            &x5,
            &mut g_col,
            MatrixViewMut::from_col_major(&mut h_col_buf, 5, 5).unwrap(),
        )
        .unwrap();

        let mut g_row = [F::ZERO; 5];
        let mut h_row_buf = [F::ZERO; 25];

        let val_row = hessian_forward_into(
            scalar_5d,
            &x5,
            &mut g_row,
            MatrixViewMut::from_row_major(&mut h_row_buf, 5, 5).unwrap(),
        )
        .unwrap();

        // Exact N * (N + 1) / 2 = 15 forward passes.
        assert_eq!(calls_5, 15);
        assert_eq!(val_col, val_row);
        assert_eq!(g_col, g_row);
        assert!((val_col - ref_val).abs() <= ad_tol * (F::ONE + ref_val.abs()));

        // Finite-difference Jacobian of the exact gradient.
        let steps5 = x5.map(|xi| optimal_step_central(xi, F::ONE));
        let fd_hess = jacobian(
            |p: [F; 5]| {
                let mut g = [F::ZERO; 5];
                gradient_into(scalar_5d, &p, &mut g).unwrap();
                g
            },
            x5,
            steps5,
        )
        .unwrap();

        let h_col = MatrixView::from_col_major(&h_col_buf, 5, 5).unwrap();
        let h_row = MatrixView::from_row_major(&h_row_buf, 5, 5).unwrap();

        for i in 0..5 {
            assert!((g_col[i] - ref_grad[i]).abs() <= ad_tol * (F::ONE + ref_grad[i].abs()));

            for j in 0..5 {
                assert_eq!(h_col[(i, j)], h_row[(i, j)]);
                assert_eq!(h_col[(i, j)], h_col[(j, i)]);
                assert!(
                    (h_col[(i, j)] - ref_hess[i][j]).abs()
                        <= ad_tol * (F::ONE + ref_hess[i][j].abs()),
                    "H[{i}][{j}]: got {}, ref {}",
                    h_col[(i, j)].to_f64(),
                    ref_hess[i][j].to_f64()
                );
                assert!(
                    (h_col[(i, j)] - fd_hess[i][j]).abs()
                        <= fd_tol * (F::ONE + ref_hess[i][j].abs()),
                    "H_fd[{i}][{j}]: got {}, fd {}",
                    h_col[(i, j)].to_f64(),
                    fd_hess[i][j].to_f64()
                );
            }
        }
    }

    check::<f64>(1e-12, 1e-7);
    check::<f32>(1e-4, 5e-3);
}

#[cfg(feature = "alloc")]
#[test]
fn runtime_ad_into_preflight_and_nonfinite_atomicity() {
    // 1. gradient_into shape mismatches leave out untouched without calling f.
    let mut grad_sentinel = [-99.0_f64; 3];
    let mut calls = 0usize;

    assert_eq!(
        gradient_into(
            |v| {
                calls += 1;
                v[0]
            },
            &[1.0, 2.0],
            &mut grad_sentinel,
        ),
        Err(Error::Shape)
    );
    assert_eq!(calls, 0);
    assert_eq!(grad_sentinel, [-99.0; 3]);

    assert_eq!(
        gradient_into(
            |_| {
                calls += 1;
                Dual::ONE
            },
            &[],
            &mut grad_sentinel[..1],
        ),
        Err(Error::Shape)
    );
    assert_eq!(calls, 0);
    assert_eq!(grad_sentinel, [-99.0; 3]);

    // 2. gradient_into non-finite primal/tangent leaves out untouched even if later pass fails.
    assert_eq!(
        gradient_into(|_| Dual::constant(f64::NAN), &[], &mut []),
        Err(Error::Range)
    );
    assert_eq!(
        gradient_into(|_| Dual::constant(f64::INFINITY), &[], &mut []),
        Err(Error::Range)
    );

    // Passes 0 and 1 yield finite derivatives; pass 2 has infinite derivative d/dx sqrt(0).
    let err = gradient_into(
        |v| v[0] * v[0] + v[1] * v[1] + v[2].sqrt(),
        &[2.0, 3.0, 0.0],
        &mut grad_sentinel,
    );

    assert_eq!(err, Err(Error::Range));
    assert_eq!(grad_sentinel, [-99.0; 3]);

    // NaN tangent on pass 1 leaves out untouched.
    let err_nan = gradient_into(
        |v| {
            if v[1].tangent != 0.0 {
                Dual::new(1.0, f64::NAN)
            } else {
                v[0] + v[1] + v[2]
            }
        },
        &[1.0, 2.0, 3.0],
        &mut grad_sentinel,
    );

    assert_eq!(err_nan, Err(Error::Range));
    assert_eq!(grad_sentinel, [-99.0; 3]);

    // 3. jacobian_forward_into shape mismatch and late-column non-finite atomicity.
    let mut jac_sentinel = [-77.0_f64; 6];

    assert_eq!(
        jacobian_forward_into(
            |_, _| {
                calls += 1;
            },
            &[1.0, 2.0],
            MatrixViewMut::from_col_major(&mut jac_sentinel, 2, 3).unwrap(),
        ),
        Err(Error::Shape)
    );
    assert_eq!(calls, 0);
    assert_eq!(jac_sentinel, [-77.0; 6]);

    // Column 0 and 1 are finite, column 2 produces +inf derivative via sqrt(0).
    let err_jac_col = jacobian_forward_into(
        |v, out| {
            out[0] = v[0] + v[1];
            out[1] = v[1] * v[2] + v[2].sqrt();
        },
        &[1.0, 2.0, 0.0],
        MatrixViewMut::from_col_major(&mut jac_sentinel, 2, 3).unwrap(),
    );

    assert_eq!(err_jac_col, Err(Error::Range));
    assert_eq!(jac_sentinel, [-77.0; 6]);

    // Non-finite primal on row-major view leaves buffer untouched.
    let err_jac_row = jacobian_forward_into(
        |v, out| {
            out[0] = v[0];
            out[1] = Dual::new(f64::INFINITY, 1.0);
        },
        &[1.0, 2.0, 3.0],
        MatrixViewMut::from_row_major(&mut jac_sentinel, 2, 3).unwrap(),
    );

    assert_eq!(err_jac_row, Err(Error::Range));
    assert_eq!(jac_sentinel, [-77.0; 6]);

    // 4. hessian_forward_into shape mismatches leave both grad_out and hess_out untouched.
    let mut h_grad = [-55.0_f64; 3];
    let mut h_buf = [-44.0_f64; 9];

    assert_eq!(
        hessian_forward_into(
            |_| {
                calls += 1;
                HyperDual::ZERO
            },
            &[1.0, 2.0],
            &mut h_grad,
            MatrixViewMut::from_col_major(&mut h_buf[..4], 2, 2).unwrap(),
        ),
        Err(Error::Shape)
    );
    assert_eq!(calls, 0);
    assert_eq!(h_grad, [-55.0; 3]);
    assert_eq!(h_buf, [-44.0; 9]);

    assert_eq!(
        hessian_forward_into(
            |_| {
                calls += 1;
                HyperDual::ZERO
            },
            &[1.0, 2.0, 3.0],
            &mut h_grad,
            MatrixViewMut::from_row_major(&mut h_buf[..6], 2, 3).unwrap(),
        ),
        Err(Error::Shape)
    );
    assert_eq!(calls, 0);
    assert_eq!(h_grad, [-55.0; 3]);
    assert_eq!(h_buf, [-44.0; 9]);

    // n = 0 non-finite primal.
    let mut empty = [0.0_f64; 0];

    assert_eq!(
        hessian_forward_into(
            |_| HyperDual::constant(f64::NAN),
            &[],
            &mut [],
            MatrixViewMut::from_col_major(&mut empty, 0, 0).unwrap(),
        ),
        Err(Error::Range)
    );

    // Late diagonal failure (i = 2) leaves grad_out and hess_out untouched.
    let err_h_diag = hessian_forward_into(
        |v| v[0] * v[0] + v[1] * v[1] + v[2].sqrt(),
        &[1.0, 2.0, 0.0],
        &mut h_grad,
        MatrixViewMut::from_col_major(&mut h_buf, 3, 3).unwrap(),
    );

    assert_eq!(err_h_diag, Err(Error::Range));
    assert_eq!(h_grad, [-55.0; 3]);
    assert_eq!(h_buf, [-44.0; 9]);

    // Late mixed partial failure (i = 1, j = 2) leaves grad_out and hess_out untouched.
    let err_h_mixed = hessian_forward_into(
        |v| {
            if v[1].eps1 != 0.0 && v[2].eps2 != 0.0 {
                HyperDual::new(1.0, 0.0, 0.0, f64::NAN)
            } else {
                v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
            }
        },
        &[1.0, 2.0, 3.0],
        &mut h_grad,
        MatrixViewMut::from_row_major(&mut h_buf, 3, 3).unwrap(),
    );

    assert_eq!(err_h_mixed, Err(Error::Range));
    assert_eq!(h_grad, [-55.0; 3]);
    assert_eq!(h_buf, [-44.0; 9]);
}

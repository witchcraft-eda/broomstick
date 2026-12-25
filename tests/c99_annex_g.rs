//! C99 Annex G complex arithmetic and elementary function conformance suite.
//!
//! Tests `broomstick::complex::Complex<f64>` and `Complex<f32>` across C99
//! Annex G.5 (`*`, `/`) and Annex G.6 (`sqrt`, `ln`, `exp`, `sin`, `cos`,
//! `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`,
//! `atanh`, `powf`) edge-value tables, branch cuts, signed zeros, and extreme
//! exponent scaling.

use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

use broomstick::complex::{Complex, Float};

const THREE_FRAC_PI_4: f64 = 3.0 * FRAC_PI_4;

#[derive(Clone, Copy, Debug)]
enum Expect {
    PosZero,
    NegZero,
    AnyZero,
    PosInf,
    NegInf,
    AnyInf,
    Nan,
    Exact(f64),
    Approx(f64),
}

fn check_part<T: Float>(got: T, expect: Expect, ctx: &str) {
    let g = got.to_f64();

    match expect {
        Expect::PosZero => assert!(
            g == 0.0 && !g.is_sign_negative(),
            "{ctx}: expected +0.0, got {g:?}"
        ),
        Expect::NegZero => assert!(
            g == 0.0 && g.is_sign_negative(),
            "{ctx}: expected -0.0, got {g:?}"
        ),
        Expect::AnyZero => assert!(g == 0.0, "{ctx}: expected ±0.0, got {g:?}"),
        Expect::PosInf => assert!(
            g.is_infinite() && g.is_sign_positive(),
            "{ctx}: expected +inf, got {g:?}"
        ),
        Expect::NegInf => assert!(
            g.is_infinite() && g.is_sign_negative(),
            "{ctx}: expected -inf, got {g:?}"
        ),
        Expect::AnyInf => assert!(g.is_infinite(), "{ctx}: expected ±inf, got {g:?}"),
        Expect::Nan => assert!(g.is_nan(), "{ctx}: expected NaN, got {g:?}"),
        Expect::Exact(v) => {
            let ev = T::from_f64(v).to_f64();
            assert!(
                g == ev && g.is_sign_negative() == ev.is_sign_negative(),
                "{ctx}: expected {ev:?}, got {g:?}"
            );
        }
        Expect::Approx(v) => {
            let ev = T::from_f64(v).to_f64();
            let tol = 8.0 * T::EPSILON.to_f64() * ev.abs().max(1.0);
            assert!(
                (g - ev).abs() <= tol && g.is_sign_negative() == ev.is_sign_negative(),
                "{ctx}: expected ~{ev:?}, got {g:?}"
            );
        }
    }
}

fn check_complex<T: Float>(got: Complex<T>, re: Expect, im: Expect, label: &str) {
    check_part(got.re, re, &format!("{label}.re"));
    check_part(got.im, im, &format!("{label}.im"));
}

fn is_c99_inf<T: Float>(z: Complex<T>) -> bool {
    z.re.is_infinite() || z.im.is_infinite()
}

fn is_c99_zero<T: Float>(z: Complex<T>) -> bool {
    z.re.is_zero() && z.im.is_zero()
}

fn run_mul_div_suite<T: Float>() {
    let c = |r: f64, i: f64| Complex::new(T::from_f64(r), T::from_f64(i));
    let inf = f64::INFINITY;
    let nan = f64::NAN;

    // C99 G.5.1: infinity * finite nonzero = infinity (at least one infinite component).
    for lhs in [
        c(inf, 0.0),
        c(-inf, 0.0),
        c(0.0, inf),
        c(inf, inf),
        c(inf, nan),
        c(nan, inf),
    ] {
        for rhs in [c(1.0, 0.0), c(-2.0, 0.0), c(0.0, 3.0), c(1.0, -2.0)] {
            let p1 = lhs * rhs;
            let p2 = rhs * lhs;

            assert!(is_c99_inf(p1), "{lhs:?} * {rhs:?} = {p1:?} must be C99 inf");
            assert!(is_c99_inf(p2), "{rhs:?} * {lhs:?} = {p2:?} must be C99 inf");
        }
    }

    // C99 G.5.1: infinity * infinity = infinity.
    for lhs in [c(inf, 0.0), c(0.0, inf), c(inf, inf), c(inf, nan)] {
        for rhs in [c(inf, 0.0), c(0.0, inf), c(inf, -inf), c(nan, inf)] {
            let p = lhs * rhs;
            assert!(is_c99_inf(p), "{lhs:?} * {rhs:?} = {p:?} must be C99 inf");
        }
    }

    // C99 G.5.1: infinity * zero = NaN + i NaN.
    for lhs in [c(inf, 0.0), c(0.0, inf), c(inf, inf), c(inf, nan)] {
        let p = lhs * c(0.0, 0.0);
        assert!(
            p.re.is_nan() && p.im.is_nan(),
            "{lhs:?} * 0 = {p:?} must be NaN"
        );
    }

    // C99 G.5.1 / G.5.2: finite / infinity = zero (with conjugate sign).
    for num in [c(0.0, 0.0), c(1.0, 0.0), c(0.0, 1.0), c(-3.0, 4.0)] {
        for den in [
            c(inf, 0.0),
            c(-inf, 0.0),
            c(0.0, inf),
            c(inf, inf),
            c(inf, nan),
            c(nan, inf),
        ] {
            let q = num / den;
            assert!(is_c99_zero(q), "{num:?} / {den:?} = {q:?} must be C99 zero");
        }
    }

    // C99 G.5.1 / G.5.2: nonzero finite or infinite / zero = infinity.
    for num in [
        c(1.0, 0.0),
        c(-1.0, 0.0),
        c(0.0, 1.0),
        c(1.0, 2.0),
        c(inf, 0.0),
        c(inf, nan),
    ] {
        for den in [c(0.0, 0.0), c(-0.0, 0.0), c(0.0, -0.0), c(-0.0, -0.0)] {
            let q = num / den;
            assert!(is_c99_inf(q), "{num:?} / {den:?} = {q:?} must be C99 inf");
        }
    }

    // C99 G.5.1: infinite / finite nonzero = infinity.
    for num in [
        c(inf, 0.0),
        c(0.0, -inf),
        c(inf, inf),
        c(inf, nan),
        c(nan, inf),
    ] {
        for den in [c(1.0, 0.0), c(0.0, -2.0), c(3.0, 4.0)] {
            let q = num / den;
            assert!(is_c99_inf(q), "{num:?} / {den:?} = {q:?} must be C99 inf");
        }
    }

    // Indeterminate 0 / 0 and inf / inf -> NaN + i NaN.
    let q0 = c(0.0, 0.0) / c(0.0, 0.0);
    assert!(q0.re.is_nan() && q0.im.is_nan(), "0 / 0 = {q0:?}");

    let qi = c(inf, 0.0) / c(inf, 0.0);
    assert!(qi.re.is_nan() && qi.im.is_nan(), "inf / inf = {qi:?}");

    // Extreme finite scaling avoids spurious overflow/underflow.
    let big = T::MAX.to_f64() * 0.5;
    let tiny = T::MIN_POSITIVE.to_f64() * 2.0;

    let q_big = c(big, big) / c(big, -big);
    check_complex(q_big, Expect::Approx(0.0), Expect::Approx(1.0), "big / big");

    let q_tiny = c(tiny, tiny) / c(tiny, -tiny);
    check_complex(
        q_tiny,
        Expect::Approx(0.0),
        Expect::Approx(1.0),
        "tiny / tiny",
    );

    let p_scaled = c(big, big) * c(tiny, -tiny);
    assert!(
        p_scaled.is_finite(),
        "big * tiny must stay finite: {p_scaled:?}"
    );
}

fn run_sqrt_suite<T: Float>() {
    let c = |r: f64, i: f64| Complex::new(T::from_f64(r), T::from_f64(i));
    let inf = f64::INFINITY;
    let nan = f64::NAN;

    // C99 G.6.4.2 csqrt table.
    check_complex(
        c(0.0, 0.0).sqrt(),
        Expect::PosZero,
        Expect::PosZero,
        "sqrt(+0,+0)",
    );
    check_complex(
        c(-0.0, 0.0).sqrt(),
        Expect::PosZero,
        Expect::PosZero,
        "sqrt(-0,+0)",
    );
    check_complex(
        c(-0.0, -0.0).sqrt(),
        Expect::PosZero,
        Expect::NegZero,
        "sqrt(-0,-0)",
    );
    check_complex(
        c(0.0, -0.0).sqrt(),
        Expect::PosZero,
        Expect::NegZero,
        "sqrt(+0,-0)",
    );
    check_complex(
        c(-4.0, 0.0).sqrt(),
        Expect::PosZero,
        Expect::Exact(2.0),
        "sqrt(-4,+0)",
    );
    check_complex(
        c(-4.0, -0.0).sqrt(),
        Expect::PosZero,
        Expect::Exact(-2.0),
        "sqrt(-4,-0)",
    );
    check_complex(
        c(4.0, 0.0).sqrt(),
        Expect::Exact(2.0),
        Expect::PosZero,
        "sqrt(4,+0)",
    );
    check_complex(
        c(4.0, -0.0).sqrt(),
        Expect::Exact(2.0),
        Expect::NegZero,
        "sqrt(4,-0)",
    );

    // csqrt(x + i*inf) = +inf + i*inf for ALL x (including NaN and ±inf).
    for x in [-inf, -1.0, 0.0, 1.0, inf, nan] {
        check_complex(
            c(x, inf).sqrt(),
            Expect::PosInf,
            Expect::PosInf,
            "sqrt(x,+inf)",
        );
        check_complex(
            c(x, -inf).sqrt(),
            Expect::PosInf,
            Expect::NegInf,
            "sqrt(x,-inf)",
        );
    }

    // csqrt(-inf + i*y) = +0 + i*inf for finite positive y (including +0).
    check_complex(
        c(-inf, 0.0).sqrt(),
        Expect::PosZero,
        Expect::PosInf,
        "sqrt(-inf,+0)",
    );
    check_complex(
        c(-inf, 2.0).sqrt(),
        Expect::PosZero,
        Expect::PosInf,
        "sqrt(-inf,2)",
    );
    check_complex(
        c(-inf, -2.0).sqrt(),
        Expect::PosZero,
        Expect::NegInf,
        "sqrt(-inf,-2)",
    );

    // csqrt(+inf + i*y) = +inf + i*0 for finite positive y.
    check_complex(
        c(inf, 0.0).sqrt(),
        Expect::PosInf,
        Expect::PosZero,
        "sqrt(+inf,+0)",
    );
    check_complex(
        c(inf, 2.0).sqrt(),
        Expect::PosInf,
        Expect::PosZero,
        "sqrt(+inf,2)",
    );
    check_complex(
        c(inf, -2.0).sqrt(),
        Expect::PosInf,
        Expect::NegZero,
        "sqrt(+inf,-2)",
    );

    // NaN combinations.
    check_complex(
        c(-inf, nan).sqrt(),
        Expect::Nan,
        Expect::AnyInf,
        "sqrt(-inf,NaN)",
    );
    check_complex(
        c(inf, nan).sqrt(),
        Expect::PosInf,
        Expect::Nan,
        "sqrt(+inf,NaN)",
    );
    check_complex(c(1.0, nan).sqrt(), Expect::Nan, Expect::Nan, "sqrt(1,NaN)");
    check_complex(c(nan, 1.0).sqrt(), Expect::Nan, Expect::Nan, "sqrt(NaN,1)");
    check_complex(c(nan, 0.0).sqrt(), Expect::Nan, Expect::Nan, "sqrt(NaN,0)");
    check_complex(
        c(nan, nan).sqrt(),
        Expect::Nan,
        Expect::Nan,
        "sqrt(NaN,NaN)",
    );
}

fn run_exp_suite<T: Float>() {
    let c = |r: f64, i: f64| Complex::new(T::from_f64(r), T::from_f64(i));
    let inf = f64::INFINITY;
    let nan = f64::NAN;

    // C99 G.6.3.1 cexp table.
    check_complex(
        c(0.0, 0.0).exp(),
        Expect::Exact(1.0),
        Expect::PosZero,
        "exp(+0,+0)",
    );
    check_complex(
        c(-0.0, 0.0).exp(),
        Expect::Exact(1.0),
        Expect::PosZero,
        "exp(-0,+0)",
    );
    check_complex(
        c(0.0, -0.0).exp(),
        Expect::Exact(1.0),
        Expect::NegZero,
        "exp(+0,-0)",
    );

    check_complex(c(1.0, inf).exp(), Expect::Nan, Expect::Nan, "exp(1,+inf)");
    check_complex(c(1.0, nan).exp(), Expect::Nan, Expect::Nan, "exp(1,NaN)");

    check_complex(
        c(inf, 0.0).exp(),
        Expect::PosInf,
        Expect::PosZero,
        "exp(+inf,+0)",
    );
    check_complex(
        c(inf, -0.0).exp(),
        Expect::PosInf,
        Expect::NegZero,
        "exp(+inf,-0)",
    );
    check_complex(
        c(-inf, 0.0).exp(),
        Expect::PosZero,
        Expect::PosZero,
        "exp(-inf,+0)",
    );
    check_complex(
        c(-inf, 1.0).exp(),
        Expect::PosZero,
        Expect::PosZero,
        "exp(-inf,1)",
    );
    check_complex(
        c(-inf, 2.0).exp(),
        Expect::NegZero,
        Expect::PosZero,
        "exp(-inf,2)",
    );
    check_complex(
        c(inf, 1.0).exp(),
        Expect::PosInf,
        Expect::PosInf,
        "exp(+inf,1)",
    );
    check_complex(
        c(inf, 2.0).exp(),
        Expect::NegInf,
        Expect::PosInf,
        "exp(+inf,2)",
    );

    check_complex(
        c(-inf, inf).exp(),
        Expect::AnyZero,
        Expect::AnyZero,
        "exp(-inf,+inf)",
    );
    check_complex(
        c(-inf, nan).exp(),
        Expect::AnyZero,
        Expect::AnyZero,
        "exp(-inf,NaN)",
    );
    check_complex(
        c(inf, inf).exp(),
        Expect::AnyInf,
        Expect::Nan,
        "exp(+inf,+inf)",
    );
    check_complex(
        c(inf, nan).exp(),
        Expect::AnyInf,
        Expect::Nan,
        "exp(+inf,NaN)",
    );

    check_complex(
        c(nan, 0.0).exp(),
        Expect::Nan,
        Expect::PosZero,
        "exp(NaN,+0)",
    );
    check_complex(
        c(nan, -0.0).exp(),
        Expect::Nan,
        Expect::NegZero,
        "exp(NaN,-0)",
    );
    check_complex(c(nan, 1.0).exp(), Expect::Nan, Expect::Nan, "exp(NaN,1)");
    check_complex(c(nan, inf).exp(), Expect::Nan, Expect::Nan, "exp(NaN,+inf)");
    check_complex(c(nan, nan).exp(), Expect::Nan, Expect::Nan, "exp(NaN,NaN)");
}

fn run_ln_suite<T: Float>() {
    let c = |r: f64, i: f64| Complex::new(T::from_f64(r), T::from_f64(i));
    let inf = f64::INFINITY;
    let nan = f64::NAN;

    // C99 G.6.3.2 clog table.
    check_complex(
        c(-0.0, 0.0).ln(),
        Expect::NegInf,
        Expect::Approx(PI),
        "ln(-0,+0)",
    );
    check_complex(
        c(-0.0, -0.0).ln(),
        Expect::NegInf,
        Expect::Approx(-PI),
        "ln(-0,-0)",
    );
    check_complex(
        c(0.0, 0.0).ln(),
        Expect::NegInf,
        Expect::PosZero,
        "ln(+0,+0)",
    );
    check_complex(
        c(0.0, -0.0).ln(),
        Expect::NegInf,
        Expect::NegZero,
        "ln(+0,-0)",
    );

    check_complex(
        c(1.0, inf).ln(),
        Expect::PosInf,
        Expect::Approx(FRAC_PI_2),
        "ln(1,+inf)",
    );
    check_complex(
        c(-1.0, inf).ln(),
        Expect::PosInf,
        Expect::Approx(FRAC_PI_2),
        "ln(-1,+inf)",
    );
    check_complex(
        c(1.0, -inf).ln(),
        Expect::PosInf,
        Expect::Approx(-FRAC_PI_2),
        "ln(1,-inf)",
    );
    check_complex(c(1.0, nan).ln(), Expect::Nan, Expect::Nan, "ln(1,NaN)");

    check_complex(
        c(-inf, 1.0).ln(),
        Expect::PosInf,
        Expect::Approx(PI),
        "ln(-inf,1)",
    );
    check_complex(
        c(-inf, -1.0).ln(),
        Expect::PosInf,
        Expect::Approx(-PI),
        "ln(-inf,-1)",
    );
    check_complex(
        c(inf, 1.0).ln(),
        Expect::PosInf,
        Expect::PosZero,
        "ln(+inf,1)",
    );
    check_complex(
        c(inf, -1.0).ln(),
        Expect::PosInf,
        Expect::NegZero,
        "ln(+inf,-1)",
    );

    check_complex(
        c(-inf, inf).ln(),
        Expect::PosInf,
        Expect::Approx(THREE_FRAC_PI_4),
        "ln(-inf,+inf)",
    );
    check_complex(
        c(inf, inf).ln(),
        Expect::PosInf,
        Expect::Approx(FRAC_PI_4),
        "ln(+inf,+inf)",
    );
    check_complex(
        c(-inf, nan).ln(),
        Expect::PosInf,
        Expect::Nan,
        "ln(-inf,NaN)",
    );
    check_complex(
        c(inf, nan).ln(),
        Expect::PosInf,
        Expect::Nan,
        "ln(+inf,NaN)",
    );
    check_complex(
        c(nan, inf).ln(),
        Expect::PosInf,
        Expect::Nan,
        "ln(NaN,+inf)",
    );
    check_complex(c(nan, 1.0).ln(), Expect::Nan, Expect::Nan, "ln(NaN,1)");
    check_complex(c(nan, 0.0).ln(), Expect::Nan, Expect::Nan, "ln(NaN,0)");
    check_complex(c(nan, nan).ln(), Expect::Nan, Expect::Nan, "ln(NaN,NaN)");
}

fn run_hyperbolic_and_trig_suite<T: Float>() {
    let c = |r: f64, i: f64| Complex::new(T::from_f64(r), T::from_f64(i));
    let inf = f64::INFINITY;
    let nan = f64::NAN;

    // C99 G.6.2.6 csinh.
    check_complex(
        c(0.0, 0.0).sinh(),
        Expect::PosZero,
        Expect::PosZero,
        "sinh(+0,+0)",
    );
    check_complex(
        c(0.0, inf).sinh(),
        Expect::PosZero,
        Expect::Nan,
        "sinh(+0,+inf)",
    );
    check_complex(
        c(0.0, nan).sinh(),
        Expect::PosZero,
        Expect::Nan,
        "sinh(+0,NaN)",
    );
    check_complex(c(1.0, inf).sinh(), Expect::Nan, Expect::Nan, "sinh(1,+inf)");
    check_complex(c(1.0, nan).sinh(), Expect::Nan, Expect::Nan, "sinh(1,NaN)");
    check_complex(
        c(inf, 0.0).sinh(),
        Expect::PosInf,
        Expect::PosZero,
        "sinh(+inf,+0)",
    );
    check_complex(
        c(inf, 1.0).sinh(),
        Expect::PosInf,
        Expect::PosInf,
        "sinh(+inf,1)",
    );
    check_complex(
        c(inf, 2.0).sinh(),
        Expect::NegInf,
        Expect::PosInf,
        "sinh(+inf,2)",
    );
    check_complex(
        c(inf, inf).sinh(),
        Expect::AnyInf,
        Expect::Nan,
        "sinh(+inf,+inf)",
    );
    check_complex(
        c(inf, nan).sinh(),
        Expect::AnyInf,
        Expect::Nan,
        "sinh(+inf,NaN)",
    );
    check_complex(
        c(nan, 0.0).sinh(),
        Expect::Nan,
        Expect::PosZero,
        "sinh(NaN,+0)",
    );
    check_complex(c(nan, 1.0).sinh(), Expect::Nan, Expect::Nan, "sinh(NaN,1)");
    check_complex(
        c(nan, nan).sinh(),
        Expect::Nan,
        Expect::Nan,
        "sinh(NaN,NaN)",
    );

    // C99 G.6.2.6 ccosh.
    check_complex(
        c(0.0, 0.0).cosh(),
        Expect::Exact(1.0),
        Expect::PosZero,
        "cosh(+0,+0)",
    );
    check_complex(
        c(0.0, inf).cosh(),
        Expect::Nan,
        Expect::AnyZero,
        "cosh(+0,+inf)",
    );
    check_complex(
        c(0.0, nan).cosh(),
        Expect::Nan,
        Expect::AnyZero,
        "cosh(+0,NaN)",
    );
    check_complex(c(1.0, inf).cosh(), Expect::Nan, Expect::Nan, "cosh(1,+inf)");
    check_complex(c(1.0, nan).cosh(), Expect::Nan, Expect::Nan, "cosh(1,NaN)");
    check_complex(
        c(inf, 0.0).cosh(),
        Expect::PosInf,
        Expect::PosZero,
        "cosh(+inf,+0)",
    );
    check_complex(
        c(inf, 1.0).cosh(),
        Expect::PosInf,
        Expect::PosInf,
        "cosh(+inf,1)",
    );
    check_complex(
        c(inf, 2.0).cosh(),
        Expect::NegInf,
        Expect::PosInf,
        "cosh(+inf,2)",
    );
    check_complex(
        c(inf, inf).cosh(),
        Expect::PosInf,
        Expect::Nan,
        "cosh(+inf,+inf)",
    );
    check_complex(
        c(inf, nan).cosh(),
        Expect::PosInf,
        Expect::Nan,
        "cosh(+inf,NaN)",
    );
    check_complex(
        c(nan, 0.0).cosh(),
        Expect::Nan,
        Expect::AnyZero,
        "cosh(NaN,+0)",
    );
    check_complex(c(nan, 1.0).cosh(), Expect::Nan, Expect::Nan, "cosh(NaN,1)");
    check_complex(
        c(nan, nan).cosh(),
        Expect::Nan,
        Expect::Nan,
        "cosh(NaN,NaN)",
    );

    // C99 G.6.2.6 ctanh.
    check_complex(
        c(0.0, 0.0).tanh(),
        Expect::PosZero,
        Expect::PosZero,
        "tanh(+0,+0)",
    );
    check_complex(
        c(0.0, inf).tanh(),
        Expect::Nan,
        Expect::Nan,
        "tanh(+0,+inf)",
    );
    check_complex(c(1.0, inf).tanh(), Expect::Nan, Expect::Nan, "tanh(1,+inf)");
    check_complex(c(0.0, nan).tanh(), Expect::Nan, Expect::Nan, "tanh(+0,NaN)");
    check_complex(c(1.0, nan).tanh(), Expect::Nan, Expect::Nan, "tanh(1,NaN)");
    check_complex(
        c(inf, 1.0).tanh(),
        Expect::Exact(1.0),
        Expect::PosZero,
        "tanh(+inf,1)",
    );
    check_complex(
        c(inf, 2.0).tanh(),
        Expect::Exact(1.0),
        Expect::NegZero,
        "tanh(+inf,2)",
    );
    check_complex(
        c(inf, inf).tanh(),
        Expect::Exact(1.0),
        Expect::AnyZero,
        "tanh(+inf,+inf)",
    );
    check_complex(
        c(inf, nan).tanh(),
        Expect::Exact(1.0),
        Expect::AnyZero,
        "tanh(+inf,NaN)",
    );
    check_complex(
        c(nan, 0.0).tanh(),
        Expect::Nan,
        Expect::PosZero,
        "tanh(NaN,+0)",
    );
    check_complex(c(nan, 1.0).tanh(), Expect::Nan, Expect::Nan, "tanh(NaN,1)");
    check_complex(
        c(nan, nan).tanh(),
        Expect::Nan,
        Expect::Nan,
        "tanh(NaN,NaN)",
    );

    // C99 G.6.1 circular identities: sin(z) = -i sinh(i z), cos(z) = cosh(i z), tan(z) = -i tanh(i z).
    check_complex(
        c(0.0, 0.0).sin(),
        Expect::PosZero,
        Expect::PosZero,
        "sin(+0,+0)",
    );
    check_complex(
        c(0.0, 0.0).cos(),
        Expect::Exact(1.0),
        Expect::NegZero,
        "cos(+0,+0)",
    );
    check_complex(
        c(0.0, 0.0).tan(),
        Expect::PosZero,
        Expect::PosZero,
        "tan(+0,+0)",
    );
    check_complex(
        c(inf, 0.0).sin(),
        Expect::Nan,
        Expect::PosZero,
        "sin(+inf,+0)",
    );
    check_complex(
        c(0.0, inf).sin(),
        Expect::PosZero,
        Expect::PosInf,
        "sin(+0,+inf)",
    );
    check_complex(
        c(0.0, inf).cos(),
        Expect::PosInf,
        Expect::NegZero,
        "cos(+0,+inf)",
    );
    check_complex(
        c(1.0, inf).tan(),
        Expect::PosZero,
        Expect::Exact(1.0),
        "tan(1,+inf)",
    );
    check_complex(
        c(2.0, inf).tan(),
        Expect::NegZero,
        Expect::Exact(1.0),
        "tan(2,+inf)",
    );
    check_complex(
        c(inf, inf).tan(),
        Expect::AnyZero,
        Expect::Exact(1.0),
        "tan(+inf,+inf)",
    );
    check_complex(c(inf, 0.0).tan(), Expect::Nan, Expect::Nan, "tan(+inf,+0)");
    check_complex(
        c(0.0, nan).tan(),
        Expect::PosZero,
        Expect::Nan,
        "tan(+0,NaN)",
    );
}

fn run_inverse_suite<T: Float>() {
    let c = |r: f64, i: f64| Complex::new(T::from_f64(r), T::from_f64(i));
    let inf = f64::INFINITY;
    let nan = f64::NAN;

    // C99 G.6.1.1 cacos.
    check_complex(
        c(0.0, 0.0).acos(),
        Expect::Approx(FRAC_PI_2),
        Expect::NegZero,
        "acos(+0,+0)",
    );
    check_complex(
        c(-0.0, 0.0).acos(),
        Expect::Approx(FRAC_PI_2),
        Expect::NegZero,
        "acos(-0,+0)",
    );
    check_complex(
        c(0.0, nan).acos(),
        Expect::Approx(FRAC_PI_2),
        Expect::Nan,
        "acos(+0,NaN)",
    );
    check_complex(
        c(-0.0, nan).acos(),
        Expect::Approx(FRAC_PI_2),
        Expect::Nan,
        "acos(-0,NaN)",
    );
    check_complex(
        c(1.0, 0.0).acos(),
        Expect::PosZero,
        Expect::NegZero,
        "acos(1,+0)",
    );
    check_complex(
        c(1.0, -0.0).acos(),
        Expect::PosZero,
        Expect::PosZero,
        "acos(1,-0)",
    );
    check_complex(
        c(1.0, inf).acos(),
        Expect::Approx(FRAC_PI_2),
        Expect::NegInf,
        "acos(1,+inf)",
    );
    check_complex(c(1.0, nan).acos(), Expect::Nan, Expect::Nan, "acos(1,NaN)");
    check_complex(
        c(-inf, 1.0).acos(),
        Expect::Approx(PI),
        Expect::NegInf,
        "acos(-inf,1)",
    );
    check_complex(
        c(inf, 1.0).acos(),
        Expect::PosZero,
        Expect::NegInf,
        "acos(+inf,1)",
    );
    check_complex(
        c(-inf, inf).acos(),
        Expect::Approx(THREE_FRAC_PI_4),
        Expect::NegInf,
        "acos(-inf,+inf)",
    );
    check_complex(
        c(inf, inf).acos(),
        Expect::Approx(FRAC_PI_4),
        Expect::NegInf,
        "acos(+inf,+inf)",
    );
    check_complex(
        c(inf, nan).acos(),
        Expect::Nan,
        Expect::AnyInf,
        "acos(+inf,NaN)",
    );
    check_complex(
        c(-inf, nan).acos(),
        Expect::Nan,
        Expect::AnyInf,
        "acos(-inf,NaN)",
    );
    check_complex(c(nan, 1.0).acos(), Expect::Nan, Expect::Nan, "acos(NaN,1)");
    check_complex(
        c(nan, inf).acos(),
        Expect::Nan,
        Expect::NegInf,
        "acos(NaN,+inf)",
    );
    check_complex(
        c(nan, nan).acos(),
        Expect::Nan,
        Expect::Nan,
        "acos(NaN,NaN)",
    );

    // C99 G.6.2.2 casinh (and casin via odd/swapped symmetry).
    check_complex(
        c(0.0, 0.0).asinh(),
        Expect::PosZero,
        Expect::PosZero,
        "asinh(+0,+0)",
    );
    check_complex(
        c(1.0, inf).asinh(),
        Expect::PosInf,
        Expect::Approx(FRAC_PI_2),
        "asinh(1,+inf)",
    );
    check_complex(
        c(0.0, inf).asinh(),
        Expect::PosInf,
        Expect::Approx(FRAC_PI_2),
        "asinh(+0,+inf)",
    );
    check_complex(
        c(1.0, nan).asinh(),
        Expect::Nan,
        Expect::Nan,
        "asinh(1,NaN)",
    );
    check_complex(
        c(inf, 1.0).asinh(),
        Expect::PosInf,
        Expect::PosZero,
        "asinh(+inf,1)",
    );
    check_complex(
        c(inf, inf).asinh(),
        Expect::PosInf,
        Expect::Approx(FRAC_PI_4),
        "asinh(+inf,+inf)",
    );
    check_complex(
        c(inf, nan).asinh(),
        Expect::PosInf,
        Expect::Nan,
        "asinh(+inf,NaN)",
    );
    check_complex(
        c(nan, 0.0).asinh(),
        Expect::Nan,
        Expect::PosZero,
        "asinh(NaN,+0)",
    );
    check_complex(
        c(nan, 1.0).asinh(),
        Expect::Nan,
        Expect::Nan,
        "asinh(NaN,1)",
    );
    check_complex(
        c(nan, inf).asinh(),
        Expect::AnyInf,
        Expect::Nan,
        "asinh(NaN,+inf)",
    );
    check_complex(
        c(nan, nan).asinh(),
        Expect::Nan,
        Expect::Nan,
        "asinh(NaN,NaN)",
    );

    // C99 G.6.2.4 cacosh.
    check_complex(
        c(0.0, 0.0).acosh(),
        Expect::PosZero,
        Expect::Approx(FRAC_PI_2),
        "acosh(+0,+0)",
    );
    check_complex(
        c(-0.0, 0.0).acosh(),
        Expect::PosZero,
        Expect::Approx(FRAC_PI_2),
        "acosh(-0,+0)",
    );
    check_complex(
        c(1.0, 0.0).acosh(),
        Expect::PosZero,
        Expect::PosZero,
        "acosh(1,+0)",
    );
    check_complex(
        c(1.0, -0.0).acosh(),
        Expect::PosZero,
        Expect::NegZero,
        "acosh(1,-0)",
    );
    check_complex(
        c(1.0, inf).acosh(),
        Expect::PosInf,
        Expect::Approx(FRAC_PI_2),
        "acosh(1,+inf)",
    );
    check_complex(
        c(1.0, nan).acosh(),
        Expect::Nan,
        Expect::Nan,
        "acosh(1,NaN)",
    );
    check_complex(
        c(-inf, 1.0).acosh(),
        Expect::PosInf,
        Expect::Approx(PI),
        "acosh(-inf,1)",
    );
    check_complex(
        c(inf, 1.0).acosh(),
        Expect::PosInf,
        Expect::PosZero,
        "acosh(+inf,1)",
    );
    check_complex(
        c(-inf, inf).acosh(),
        Expect::PosInf,
        Expect::Approx(THREE_FRAC_PI_4),
        "acosh(-inf,+inf)",
    );
    check_complex(
        c(inf, inf).acosh(),
        Expect::PosInf,
        Expect::Approx(FRAC_PI_4),
        "acosh(+inf,+inf)",
    );
    check_complex(
        c(inf, nan).acosh(),
        Expect::PosInf,
        Expect::Nan,
        "acosh(+inf,NaN)",
    );
    check_complex(
        c(-inf, nan).acosh(),
        Expect::PosInf,
        Expect::Nan,
        "acosh(-inf,NaN)",
    );
    check_complex(
        c(nan, 1.0).acosh(),
        Expect::Nan,
        Expect::Nan,
        "acosh(NaN,1)",
    );
    check_complex(
        c(nan, inf).acosh(),
        Expect::PosInf,
        Expect::Nan,
        "acosh(NaN,+inf)",
    );
    check_complex(
        c(nan, nan).acosh(),
        Expect::Nan,
        Expect::Nan,
        "acosh(NaN,NaN)",
    );

    // C99 G.6.2.5 catanh (and catan via odd/swapped symmetry).
    check_complex(
        c(0.0, 0.0).atanh(),
        Expect::PosZero,
        Expect::PosZero,
        "atanh(+0,+0)",
    );
    check_complex(
        c(0.0, nan).atanh(),
        Expect::PosZero,
        Expect::Nan,
        "atanh(+0,NaN)",
    );
    check_complex(
        c(1.0, 0.0).atanh(),
        Expect::PosInf,
        Expect::PosZero,
        "atanh(1,+0)",
    );
    check_complex(
        c(-1.0, 0.0).atanh(),
        Expect::NegInf,
        Expect::PosZero,
        "atanh(-1,+0)",
    );
    check_complex(
        c(1.0, inf).atanh(),
        Expect::PosZero,
        Expect::Approx(FRAC_PI_2),
        "atanh(1,+inf)",
    );
    check_complex(
        c(1.0, nan).atanh(),
        Expect::Nan,
        Expect::Nan,
        "atanh(1,NaN)",
    );
    check_complex(
        c(inf, 1.0).atanh(),
        Expect::PosZero,
        Expect::Approx(FRAC_PI_2),
        "atanh(+inf,1)",
    );
    check_complex(
        c(inf, inf).atanh(),
        Expect::PosZero,
        Expect::Approx(FRAC_PI_2),
        "atanh(+inf,+inf)",
    );
    check_complex(
        c(inf, nan).atanh(),
        Expect::PosZero,
        Expect::Nan,
        "atanh(+inf,NaN)",
    );
    check_complex(
        c(nan, 1.0).atanh(),
        Expect::Nan,
        Expect::Nan,
        "atanh(NaN,1)",
    );
    check_complex(
        c(nan, inf).atanh(),
        Expect::AnyZero,
        Expect::Approx(FRAC_PI_2),
        "atanh(NaN,+inf)",
    );
    check_complex(
        c(nan, nan).atanh(),
        Expect::Nan,
        Expect::Nan,
        "atanh(NaN,NaN)",
    );

    // Branch cuts on real/imaginary axes for asin, acos, acosh, atanh, atan.
    check_complex(
        c(2.0, 0.0).asin(),
        Expect::Approx(FRAC_PI_2),
        Expect::Approx(2.0_f64.acosh()),
        "asin(2,+0)",
    );
    check_complex(
        c(2.0, -0.0).asin(),
        Expect::Approx(FRAC_PI_2),
        Expect::Approx(-2.0_f64.acosh()),
        "asin(2,-0)",
    );
    check_complex(
        c(-2.0, 0.0).acosh(),
        Expect::Approx(2.0_f64.acosh()),
        Expect::Approx(PI),
        "acosh(-2,+0)",
    );
    check_complex(
        c(-2.0, -0.0).acosh(),
        Expect::Approx(2.0_f64.acosh()),
        Expect::Approx(-PI),
        "acosh(-2,-0)",
    );
    check_complex(
        c(2.0, 0.0).atanh(),
        Expect::Approx(0.5_f64.atanh()),
        Expect::Approx(FRAC_PI_2),
        "atanh(2,+0)",
    );
    check_complex(
        c(2.0, -0.0).atanh(),
        Expect::Approx(0.5_f64.atanh()),
        Expect::Approx(-FRAC_PI_2),
        "atanh(2,-0)",
    );
    check_complex(
        c(0.0, 2.0).atan(),
        Expect::Approx(FRAC_PI_2),
        Expect::Approx(0.5_f64.atanh()),
        "atan(+0,2)",
    );
    check_complex(
        c(-0.0, 2.0).atan(),
        Expect::Approx(-FRAC_PI_2),
        Expect::Approx(0.5_f64.atanh()),
        "atan(-0,2)",
    );

    // Extreme finite inputs must stay finite without overflow.
    let big = T::MAX.to_f64() * 0.5;
    assert!(c(big, big).asin().is_finite());
    assert!(c(big, big).acos().is_finite());
    assert!(c(big, big).acosh().is_finite());
    assert!(c(big, big).asinh().is_finite());
    assert!(c(big, big).atanh().is_finite());
    assert!(c(big, big).atan().is_finite());
}

fn run_powf_and_conjugate_symmetry<T: Float>() {
    let c = |r: f64, i: f64| Complex::new(T::from_f64(r), T::from_f64(i));

    // Branch cuts of powf on negative real axis with signed zero.
    check_complex(
        c(-4.0, 0.0).powf(T::from_f64(0.5)),
        Expect::PosZero,
        Expect::Exact(2.0),
        "(-4+0i)^0.5",
    );
    check_complex(
        c(-4.0, -0.0).powf(T::from_f64(0.5)),
        Expect::PosZero,
        Expect::Exact(-2.0),
        "(-4-0i)^0.5",
    );
    check_complex(
        c(0.0, 0.0).powf(T::from_f64(2.5)),
        Expect::PosZero,
        Expect::PosZero,
        "(+0+0i)^2.5",
    );
    check_complex(
        c(0.0, 0.0).powf(T::from_f64(-2.5)),
        Expect::PosInf,
        Expect::NegZero,
        "(+0+0i)^-2.5",
    );

    // Conjugate symmetry f(conj(z)) == conj(f(z)) across elementary functions.
    let probes = [
        c(0.3, 0.7),
        c(-1.5, 0.25),
        c(-2.0, 0.0),
        c(2.0, 0.0),
        c(0.0, 2.0),
    ];

    for z in probes {
        let conj_close = |a: Complex<T>, b: Complex<T>, name: &str| {
            let tol = 16.0 * T::EPSILON.to_f64() * (a.norm().to_f64().max(1.0));
            assert!(
                (a - b.conj()).norm().to_f64() <= tol,
                "{name}: f(conj({z:?})) = {a:?} != conj(f({z:?})) = {:?}",
                b.conj()
            );
        };

        conj_close(z.conj().sqrt(), z.sqrt(), "sqrt");
        conj_close(z.conj().ln(), z.ln(), "ln");
        conj_close(z.conj().exp(), z.exp(), "exp");
        conj_close(z.conj().sin(), z.sin(), "sin");
        conj_close(z.conj().cos(), z.cos(), "cos");
        conj_close(z.conj().tan(), z.tan(), "tan");
        conj_close(z.conj().sinh(), z.sinh(), "sinh");
        conj_close(z.conj().cosh(), z.cosh(), "cosh");
        conj_close(z.conj().tanh(), z.tanh(), "tanh");
        conj_close(z.conj().asin(), z.asin(), "asin");
        conj_close(z.conj().acos(), z.acos(), "acos");
        conj_close(z.conj().atan(), z.atan(), "atan");
        conj_close(z.conj().asinh(), z.asinh(), "asinh");
        conj_close(z.conj().acosh(), z.acosh(), "acosh");
        conj_close(z.conj().atanh(), z.atanh(), "atanh");
    }
}

#[test]
fn c99_annex_g_f64_conformance() {
    run_mul_div_suite::<f64>();
    run_sqrt_suite::<f64>();
    run_exp_suite::<f64>();
    run_ln_suite::<f64>();
    run_hyperbolic_and_trig_suite::<f64>();
    run_inverse_suite::<f64>();
    run_powf_and_conjugate_symmetry::<f64>();
}

#[test]
fn c99_annex_g_f32_conformance() {
    run_mul_div_suite::<f32>();
    run_sqrt_suite::<f32>();
    run_exp_suite::<f32>();
    run_ln_suite::<f32>();
    run_hyperbolic_and_trig_suite::<f32>();
    run_inverse_suite::<f32>();
    run_powf_and_conjugate_symmetry::<f32>();
}

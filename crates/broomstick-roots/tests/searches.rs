use broomstick_core::Float;
use broomstick_roots::{Bracket, Error, Options, Stop};

#[test]
fn configured_searches_observe_tolerances_and_budgets() {
    let opts = Options::<f64>::default()
        .with_x_tolerance(0.01)
        .with_residual_tolerance(0.)
        .with_max_iterations(10);

    let f = |x: f64| x * x - 2.;
    let solution = Bracket::new(1., 2.).with_options(opts).bisect(f).unwrap();
    assert_eq!(solution.reason, Stop::Width);
    assert!((solution.root - 2f64.sqrt()).abs() <= 0.01);

    let opts = opts.with_max_iterations(0);
    assert!(matches!(
        Bracket::new(1., 2.).with_options(opts).brent(f),
        Err(Error::NoConvergence { iterations: 0, .. })
    ));
    assert!(matches!(
        Bracket::new(1., 2.)
            .with_options(opts)
            .newton(1.5, |x| (f(x), 2. * x)),
        Err(Error::NoConvergence { iterations: 0, .. })
    ));

    let root = Bracket::new(1.4, 2.)
        .with_options(opts.with_residual_tolerance(0.1))
        .brent(f)
        .unwrap();
    assert_eq!(root.iterations, 0);
    assert_eq!(root.reason, Stop::Residual);

    let invalid = opts.with_x_tolerance(f64::NAN);
    assert!(matches!(
        Bracket::new(1., 2.)
            .with_options(invalid)
            .bisect(|_| panic!("invalid search")),
        Err(Error::InvalidTolerance)
    ));
}

#[test]
fn brackets_shrink_in_both_directions() {
    fn check<F: Float>() {
        for reverse in [false, true] {
            for sign in [F::ONE, -F::ONE] {
                for method in ["brent", "bisect", "newton"] {
                    let mut lo = F::ONE;
                    let mut hi = F::from_f64(2.);
                    let mut calls = 0;
                    let left = (lo, -sign);
                    let right = (hi, sign + sign);
                    let (a, b) = if reverse {
                        (right, left)
                    } else {
                        (left, right)
                    };

                    // x² - 2 has no exact zero at a binary floating-point x.
                    // Track the enclosing interval independently of the solver.
                    let mut evaluate = |x: F| {
                        assert!(lo < x && x < hi, "{method} evaluated outside the bracket");
                        calls += 1;

                        let residual = x * x - F::from_f64(2.);
                        if residual < F::ZERO {
                            lo = x;
                        } else {
                            hi = x;
                        }

                        sign * residual
                    };

                    let bracket = Bracket::cached(a, b);
                    let report = match method {
                        "brent" => bracket.brent(&mut evaluate),
                        "bisect" => bracket.bisect(&mut evaluate),
                        _ => bracket.newton(F::from_f64(1.5), |x| (evaluate(x), sign * (x + x))),
                    }
                    .unwrap();

                    assert_eq!(report.iterations, calls);
                    assert_eq!(report.reason, Stop::Adjacent);
                    assert_eq!(lo.next_float(), hi);
                    assert_eq!(report.root, if reverse { lo } else { hi });
                }
            }
        }
    }

    check::<f32>();
    check::<f64>();
}

#[test]
fn endpoints_are_lazy_and_errors_are_preserved() {
    let opts = Options::default();
    let endpoint = |x: f64| {
        if x == 0. {
            Ok(0.)
        } else {
            Err("second endpoint")
        }
    };

    for report in [
        Bracket::new(0., 1.).with_options(opts).try_brent(endpoint),
        Bracket::new(0., 1.).with_options(opts).try_bisect(endpoint),
        Bracket::new(0., 1.)
            .with_options(opts)
            .try_newton(0.5, |x| endpoint(x).map(|v| (v, 0.))),
    ] {
        assert_eq!(report.unwrap().iterations, 0);
    }

    let fail = |x: f64| {
        if x == 1. {
            Err("second endpoint")
        } else {
            Ok(-1.)
        }
    };

    for result in [
        Bracket::new(0., 1.).with_options(opts).try_brent(fail),
        Bracket::new(0., 1.).with_options(opts).try_bisect(fail),
        Bracket::new(0., 1.)
            .with_options(opts)
            .try_newton(0.5, |x| fail(x).map(|v| (v, 0.))),
    ] {
        assert!(matches!(result, Err(Error::Evaluation("second endpoint"))));
    }
}

#[test]
fn exhausted_searches_preserve_diagnostics_without_an_extra_probe() {
    let opts = Options::<f32>::default().with_max_iterations(1);
    let mut calls = 0;
    let err = Bracket::new(1., 2.)
        .with_options(opts)
        .bisect(|x| {
            calls += 1;
            x * x - 2.
        })
        .unwrap_err();

    assert_eq!(calls, 3);
    assert_eq!(
        err,
        Error::NoConvergence {
            iterations: 1,
            estimate: 1.5,
            residual: 0.25
        }
    );

    let err = Bracket::new(1., 2.)
        .with_options(opts)
        .newton(1.5, |x| (x * x - 2., 2. * x))
        .unwrap_err();
    assert_eq!(
        err,
        Error::NoConvergence {
            iterations: 1,
            estimate: 1.5,
            residual: 0.25
        }
    );

    let err = broomstick_roots::bisect_by(0., 2., 1, |_| broomstick_roots::Decision::<()>::Higher)
        .unwrap_err();
    assert_eq!(
        err,
        Error::NoMatch {
            iterations: 1,
            lower: 1.,
            upper: 2.
        }
    );
}

#[test]
fn callback_error_is_the_source() {
    use std::error::Error as _;

    let err = Bracket::new(0., 1.)
        .try_brent(|_| Err(std::io::Error::other("sensor offline")))
        .unwrap_err();
    assert_eq!(err.source().unwrap().to_string(), "sensor offline");
}

#[test]
fn newton_reuses_endpoint_derivatives_and_converges_quadratically() {
    // Reusing endpoint derivatives jumps directly to the linear root on step 1.
    for (a, b, initial, root) in [
        (0.0_f64, 2.0, 2.0, 1.9),
        (0.0, 2.0, 0.0, 0.1),
        (2.0, 0.0, 2.0, 1.9),
    ] {
        let report = Bracket::new(a, b)
            .newton(initial, |x| (x - root, 1.0))
            .unwrap();
        assert_eq!(report.iterations, 1);
        assert_eq!(report.reason, Stop::Residual);
        assert!((report.root - root).abs() <= f64::EPSILON);
    }

    // Cached brackets must still never invoke the callback at endpoints.
    let cached = Bracket::cached((0.0_f64, -1.9), (2.0, 0.1))
        .newton(2.0, |x| {
            assert!(0.0 < x && x < 2.0);
            (x - 1.9, 1.0)
        })
        .unwrap();
    assert!((cached.root - 1.9).abs() <= f64::EPSILON);

    // Simple root converges to adjacent floats without forced periodic bisections.
    let sqrt2 = Bracket::new(1.0_f64, 2.0)
        .newton(1.5, |x| (x * x - 2.0, 2.0 * x))
        .unwrap();
    assert_eq!(sqrt2.reason, Stop::Adjacent);
    assert!(
        sqrt2.iterations <= 7,
        "expected quadratic convergence without forced bisection, got {} iterations",
        sqrt2.iterations
    );

    // Divergent Newton (cbrt: x -> -2x) is safeguarded to convergence.
    let cbrt = Bracket::new(-1.0_f64, 2.0)
        .with_options(Options::default().with_x_tolerance(1e-14))
        .newton(0.1, |x| {
            let y = x.cbrt();
            let d = if x == 0.0 {
                f64::INFINITY
            } else {
                1.0 / (3.0 * y * y)
            };
            (y, d)
        })
        .unwrap();
    assert!(cbrt.root.abs() <= 1e-14);

    // High-multiplicity root triggers RTSAFE bisection rather than slow linear steps.
    let mult = Bracket::new(0.0_f64, 1.0)
        .with_options(Options::default().with_x_tolerance(1e-12))
        .newton(0.9, |x| {
            let t = x - 0.3;
            (t.powi(5), 5.0 * t.powi(4))
        })
        .unwrap();
    assert!((mult.root - 0.3).abs() <= 1e-12);
    assert!(
        mult.iterations <= 90,
        "expected safeguarded convergence on multiplicity-5 root, got {} iterations",
        mult.iterations
    );

    // Extreme brackets do not overflow width or step tracking.
    let wide = Bracket::new(-f64::MAX, f64::MAX)
        .newton(1.0, |x| (x - 0.5, 1.0))
        .unwrap();
    assert_eq!(wide.root, 0.5);
    assert_eq!(wide.iterations, 2);
}

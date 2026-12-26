//! Run with cargo bench --features full --bench numerics [-- filter].

use std::hint::black_box;
use std::time::{Duration, Instant};

use broomstick::core::poly;
use broomstick::differentiation::{Dual, HyperDual, Jet, gradient, hessian_forward};
use broomstick::interpolation::{Axis, BicubicGrid, Boundary, Cursor, Curve, Interpolation};
use broomstick::quadrature::AdaptiveOptions;
use broomstick::sum::{Neumaier, OnlineStats, SumAlgorithm};
use broomstick::{Complex64, Interval, interval, roots, simd};

const LEN: usize = 4096;
const SAMPLES: usize = 9;
const MIN_TIME: Duration = Duration::from_millis(10);

fn measure<T>(name: &str, count: usize, mut operation: impl FnMut() -> T) {
    if !std::env::args()
        .skip(1)
        .filter(|a| !a.starts_with('-'))
        .all(|a| name.contains(&a))
    {
        return;
    }

    let mut time = |iterations| {
        let start = Instant::now();

        for _ in 0..iterations {
            black_box(operation());
        }

        start.elapsed()
    };

    // Warm up and calibrate separately so fast scalar operations and whole
    // slice kernels get comparable sampling time.
    let mut iterations = 1usize;

    while time(iterations) < MIN_TIME {
        iterations *= 2;
    }

    let mut samples = std::array::from_fn::<_, SAMPLES, _>(|_| time(iterations));
    samples.sort_unstable();

    let ns = samples[SAMPLES / 2].as_secs_f64() * 1e9 / iterations as f64;
    println!("{name:<32} {ns:>12.2} {:>12.3}", ns / count as f64);
}

fn complex() {
    let a = Complex64::new(0.25, -1.5);
    let b = Complex64::new(3.75, 0.125);

    measure("complex/multiply", 1, || black_box(a) * black_box(b));
    measure("complex/divide", 1, || black_box(a) / black_box(b));
    measure("complex/sin_cos", 1, || black_box(a).sin_cos());
    measure("complex/powc", 1, || black_box(a).powc(black_box(b)));
}

fn slices() {
    let input: Vec<f64> = (0..LEN).map(|i| (i as f64 * 0.01).sin()).collect();
    let rhs: Vec<f64> = (0..LEN).map(|i| (i as f64 * 0.02).cos()).collect();
    let add: Vec<f64> = (0..LEN).map(|i| (i as f64) * 1e-4).collect();
    let single: Vec<f32> = input.iter().map(|&x| x as f32).collect();
    let single_rhs: Vec<f32> = rhs.iter().map(|&x| x as f32).collect();
    let single_add: Vec<f32> = add.iter().map(|&x| x as f32).collect();
    let mut out = vec![0.; LEN];
    let mut out32 = vec![0.; LEN];

    measure("sum/neumaier", LEN, || {
        Neumaier::sum(black_box(&input).iter().copied())
    });
    measure("sum/simd_blocked", LEN, || {
        simd::sum_blocked_neumaier(black_box(&input))
    });
    measure("sum/online_stats", LEN, || {
        black_box(&input)
            .iter()
            .copied()
            .collect::<OnlineStats<f64>>()
    });
    measure("simd/sum_blocked_f32", LEN, || {
        simd::sum_blocked_neumaier(black_box(&single))
    });
    measure("simd/dot_f32", LEN, || {
        simd::dot_blocked_neumaier(black_box(&single), black_box(&single_rhs)).unwrap()
    });
    measure("simd/dot_f64", LEN, || {
        simd::dot_blocked_neumaier(black_box(&input), black_box(&rhs)).unwrap()
    });
    measure("simd/min_max_f32", LEN, || {
        simd::min_max(black_box(&single))
    });
    measure("simd/min_max_f64", LEN, || simd::min_max(black_box(&input)));
    measure("simd/max_abs_f32", LEN, || {
        simd::max_abs(black_box(&single))
    });
    measure("simd/max_abs_f64", LEN, || simd::max_abs(black_box(&input)));
    measure("simd/sum_abs_f32", LEN, || {
        simd::sum_abs(black_box(&single))
    });
    measure("simd/norm_l2_f32", LEN, || {
        simd::norm_l2(black_box(&single))
    });

    measure("simd/scale_f32", LEN, || {
        simd::scale_into(black_box(&single), black_box(&mut out32), 1.8).unwrap();
    });
    measure("simd/scale_f64", LEN, || {
        simd::scale_into(black_box(&input), black_box(&mut out), 1.8).unwrap();
    });
    measure("simd/affine_f32", LEN, || {
        simd::affine_into(black_box(&single), black_box(&mut out32), 1.8, 32.).unwrap();
    });
    measure("simd/affine_f64", LEN, || {
        simd::affine_into(black_box(&input), black_box(&mut out), 1.8, 32.).unwrap();
    });
    measure("simd/axpy_f32", LEN, || {
        simd::axpy_into(1.5_f32, black_box(&single), black_box(&mut out32)).unwrap();
    });
    measure("simd/axpby_f32", LEN, || {
        simd::axpby_into(
            1.5_f32,
            black_box(&single),
            -0.5_f32,
            black_box(&single_rhs),
            black_box(&mut out32),
        )
        .unwrap();
    });
    measure("simd/axpby_f64", LEN, || {
        simd::axpby_into(
            1.5_f64,
            black_box(&input),
            -0.5_f64,
            black_box(&rhs),
            black_box(&mut out),
        )
        .unwrap();
    });
    measure("simd/fma_f32", LEN, || {
        simd::fma_into(
            black_box(&single),
            black_box(&single_rhs),
            black_box(&single_add),
            black_box(&mut out32),
        )
        .unwrap();
    });
    measure("simd/clamp_f32", LEN, || {
        simd::clamp_into(black_box(&single), black_box(&mut out32), -0.5_f32, 0.5_f32).unwrap();
    });
    measure("simd/clamp_f64", LEN, || {
        simd::clamp_into(black_box(&input), black_box(&mut out), -0.5_f64, 0.5_f64).unwrap();
    });

    let pos64: Vec<f64> = (0..LEN).map(|i| 0.25 + (i as f64) * 0.01).collect();
    let pos32: Vec<f32> = pos64.iter().map(|&x| x as f32).collect();
    let mut cos64 = vec![0.0_f64; LEN];
    let mut cos32 = vec![0.0_f32; LEN];

    measure("elem/exp_f64", LEN, || {
        simd::elem::exp_into(black_box(&input), black_box(&mut out)).unwrap();
    });
    measure("elem/exp_f64_scalar", LEN, || {
        for (&x, y) in black_box(&input).iter().zip(black_box(&mut out)) {
            *y = x.exp();
        }
    });
    measure("elem/exp_f32", LEN, || {
        simd::elem::exp_into(black_box(&single), black_box(&mut out32)).unwrap();
    });
    measure("elem/ln_f64", LEN, || {
        simd::elem::ln_into(black_box(&pos64), black_box(&mut out)).unwrap();
    });
    measure("elem/ln_f32", LEN, || {
        simd::elem::ln_into(black_box(&pos32), black_box(&mut out32)).unwrap();
    });
    measure("elem/sin_cos_f64", LEN, || {
        simd::elem::sin_cos_into(
            black_box(&input),
            black_box(&mut out),
            black_box(&mut cos64),
        )
        .unwrap();
    });
    measure("elem/sin_cos_f32", LEN, || {
        simd::elem::sin_cos_into(
            black_box(&single),
            black_box(&mut out32),
            black_box(&mut cos32),
        )
        .unwrap();
    });
    measure("elem/tanh_f64", LEN, || {
        simd::elem::tanh_into(black_box(&input), black_box(&mut out)).unwrap();
    });
    measure("elem/limexp_f64", LEN, || {
        simd::elem::limexp_into(black_box(&pos64), black_box(&mut out), 40.0).unwrap();
    });
    measure("elem/softplus_f64", LEN, || {
        simd::elem::softplus_into(black_box(&input), black_box(&mut out)).unwrap();
    });

    for &n in &[64usize, 1024, 65536] {
        let xs: Vec<f64> = (0..n).map(|i| (i as f64 * 0.01).sin()).collect();
        let ys: Vec<f64> = (0..n).map(|i| (i as f64 * 0.02).cos()).collect();
        let zs: Vec<f64> = (0..n).map(|i| (i as f64) * 1e-4).collect();
        let mut dst = vec![0.0_f64; n];

        measure(&format!("simd/axpy_f64/{n}"), n, || {
            simd::axpy_into(1.5, black_box(&xs), black_box(&mut dst)).unwrap();
        });
        measure(&format!("simd/fma_f64/{n}"), n, || {
            simd::fma_into(
                black_box(&xs),
                black_box(&ys),
                black_box(&zs),
                black_box(&mut dst),
            )
            .unwrap();
        });
        measure(&format!("simd/prefix_sum_f64/{n}"), n, || {
            simd::prefix_sum_into(black_box(&xs), black_box(&mut dst)).unwrap();
        });
        measure(&format!("simd/norm_l2_f64/{n}"), n, || {
            simd::norm_l2(black_box(&xs))
        });
        measure(&format!("simd/sum_abs_f64/{n}"), n, || {
            simd::sum_abs(black_box(&xs))
        });
    }
}

fn interpolation() {
    let knots: Vec<_> = (0..LEN).map(|i| i as f64).collect();
    let samples = knots.iter().map(|x| (x / 20.).sin()).collect();
    let axis = Axis::new(knots, Boundary::Reject);
    let curve = Curve::new(axis, samples, Interpolation::MonotoneCubic).unwrap();

    // Sixteen queries per segment, in the same order for each run.
    let positions: Vec<_> = (0..LEN).map(|i| 1000. + i as f64 / 16.).collect();

    measure("curve/value", LEN, || {
        for &x in black_box(&positions) {
            black_box(curve.sample(x).unwrap());
        }
    });

    measure("curve/value_cached", LEN, || {
        let mut cursor = Cursor::default();

        for &x in black_box(&positions) {
            black_box(curve.sample_with_cursor(x, &mut cursor).unwrap());
        }
    });

    measure("curve/uncached", LEN, || {
        for &x in black_box(&positions) {
            black_box(curve.sample_with_slope(x).unwrap());
        }
    });

    measure("curve/cached", LEN, || {
        let mut cursor = Cursor::default();

        for &x in black_box(&positions) {
            black_box(curve.sample_with_slope_and_cursor(x, &mut cursor).unwrap());
        }
    });

    let xs: Vec<f64> = (0..32).map(|i| i as f64).collect();
    let ys: Vec<f64> = (0..32).map(|i| i as f64).collect();
    let mut vals = Vec::with_capacity(32 * 32);

    for &x in &xs {
        for &y in &ys {
            vals.push((x * 0.2).sin() * (y * 0.2).cos());
        }
    }

    let grid = BicubicGrid::new(
        [
            Axis::new(xs, Boundary::Clamp),
            Axis::new(ys, Boundary::Clamp),
        ],
        vals,
    )
    .unwrap();

    measure("grid/bicubic", 1, || {
        grid.sample_with_gradient(black_box([15.3, 12.7])).unwrap()
    });
}

fn polynomials_and_ad() {
    measure("core/cubic_roots", 1, || {
        poly::cubic_roots(
            black_box(1.0_f64),
            black_box(-6.0),
            black_box(11.0),
            black_box(-6.0),
        )
    });

    measure("diff/dual_elem", 1, || {
        let x = Dual::variable(black_box(1.25_f64));
        (x.sin().exp() / (x * x + 1.0).sqrt()).into_parts()
    });

    measure("diff/jet_grad4", 1, || {
        gradient(
            |[a, b, c, d]: [Jet<f64, 4>; 4]| (a * b + c).sin() + (d * d + 1.0).ln(),
            black_box([1.1_f64, -0.5, 0.7, 2.3]),
        )
    });

    measure("diff/hyper_dual_hess3", 1, || {
        hessian_forward(
            |[a, b, c]: [HyperDual<f64>; 3]| (a * b).exp() * c.sin() + (a * a + c * c + 1.0).ln(),
            black_box([1.1_f64, -0.5, 0.7]),
        )
    });
}

fn intervals() {
    let a = Interval::<f64>::from_bounds(-1.25, 2.5).unwrap();
    let b = Interval::<f64>::from_bounds(0.5, 1.5).unwrap();

    measure("interval/multiply", 1, || black_box(a) * black_box(b));
    measure("interval/exp", 1, || black_box(a).exp());
    measure("interval/ln", 1, || black_box(b).ln().unwrap());
    measure("interval/atan", 1, || black_box(a).atan());
    measure("interval/sinh", 1, || black_box(a).sinh());
    measure("interval/asin", 1, || {
        black_box(Interval::<f64>::from_bounds(-0.5, 0.5).unwrap())
            .asin()
            .unwrap()
    });

    let lhs = vec![a; LEN];
    let rhs = vec![b; LEN];
    let mut out = vec![Interval::empty(); LEN];

    measure("interval/mul_into", LEN, || {
        interval::mul_into(black_box(&lhs), black_box(&rhs), black_box(&mut out)).unwrap();
    });
}

fn searches() {
    let f = |x: f64| x * x - 2.;

    measure("roots/brent", 1, || {
        roots::brent(black_box(1.), 2., f).unwrap()
    });
    measure("roots/toms748", 1, || {
        roots::toms748(black_box(1.), 2., f).unwrap()
    });
    measure("roots/bisect", 1, || {
        roots::bisect(black_box(1.), 2., f).unwrap()
    });
    measure("roots/newton", 1, || {
        roots::newton(black_box(1.), 2., 1.5, |x| (f(x), 2. * x)).unwrap()
    });
    measure("roots/minimize_brent", 1, || {
        roots::minimize_brent(black_box(-2.0_f64), 5.0, |x| (x - 1.3).powi(2)).unwrap()
    });
}

fn quadrature() {
    let opts = AdaptiveOptions::default()
        .with_abs_tol(1e-10)
        .with_rel_tol(1e-10);

    measure("quadrature/gk15", 1, || {
        opts.gauss_kronrod(black_box(0.0), 1.0, |x| 1.0 / (1.0 + 25.0 * x * x))
            .unwrap()
    });
    measure("quadrature/tanh_sinh", 1, || {
        opts.tanh_sinh(black_box(0.0), 1.0, |x| 1.0 / x.sqrt())
            .unwrap()
    });
}

fn main() {
    println!(
        "{}-{} | {SAMPLES} samples | {LEN} items per batch",
        std::env::consts::ARCH,
        std::env::consts::OS
    );
    println!("{:<32} {:>12} {:>12}", "Benchmark", "ns/call", "ns/item");
    complex();
    slices();
    polynomials_and_ad();
    interpolation();
    intervals();
    quadrature();
    searches();
}

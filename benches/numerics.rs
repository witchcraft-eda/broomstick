//! Run with `cargo bench --features full --bench numerics [-- [--json] [filter]]`.

use std::cell::RefCell;
use std::hint::black_box;
use std::time::{Duration, Instant};

use broomstick::core::smooth::smooth_exp_lim;
use broomstick::core::{Elementary, poly};
use broomstick::differentiation::{
    Dual, DualBatch, HvpWorkspace, HyperDual, Jet, SparseJacobianWorkspace, SparsityPattern,
    color_jacobian_columns, gradient, hessian_forward, hvp_into,
    sparse_jacobian_forward_batched_into, sparse_jacobian_forward_into,
};
use broomstick::interpolation::{
    Axis, BicubicGrid, Boundary, Cursor, Curve, GaussianProcess, GpKernel, GradientEnhancedGp,
    Interpolation, SparseGp, SparseGpMethod, select_inducing_farthest,
};
use broomstick::quadrature::{
    AdaptiveOptions, filon_clenshaw_curtis, gauss_hermite_rule, levin_collocation,
};
use broomstick::stats::ObjectiveSense;
use broomstick::stats::acquisition::{Ehvi2dCache, Ehvi3dCache, QnehviWorkspace, ehvi_2d, ehvi_3d};
use broomstick::stats::qmc::{
    InterlacedLattice, OwenSobol, Rank1Lattice, Sobol, Sobol64, SobolFixed,
};
use broomstick::sum::{Neumaier, OnlineStats, SumAlgorithm, dot2};
use broomstick::views::{
    AlignedBuf, AoSoALayout, AoSoAViewMut, CacheLine128Buf, MatrixLayout, MatrixView, MatrixViewMut,
};
use broomstick::{Complex64, Interval, interval, roots, simd};

const LEN: usize = 4096;
const SAMPLES: usize = 9;
const MIN_TIME: Duration = Duration::from_millis(10);

thread_local! {
    static JSON_MODE: RefCell<bool> = const { RefCell::new(false) };
    static RECORDS: RefCell<Vec<(String, f64, f64)>> = const { RefCell::new(Vec::new()) };
}

fn matches_filter(name: &str) -> bool {
    std::env::args()
        .skip(1)
        .filter(|a| !a.starts_with('-'))
        .all(|a| name.contains(&a))
}

fn measure<T>(name: &str, count: usize, mut operation: impl FnMut() -> T) {
    if !matches_filter(name) {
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
    let ns_per_item = ns / count as f64;

    if JSON_MODE.with(|m| *m.borrow()) {
        RECORDS.with(|r| r.borrow_mut().push((name.to_owned(), ns, ns_per_item)));
    } else {
        println!("{name:<32} {ns:>12.2} {:>12.3}", ns_per_item);
    }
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

    let other: Vec<f64> = (0..LEN).map(|i| (i as f64 * 0.017).cos()).collect();
    let other32: Vec<f32> = other.iter().map(|&x| x as f32).collect();

    measure("sum/neumaier", LEN, || {
        Neumaier::sum(black_box(&input).iter().copied())
    });
    measure("sum/simd_blocked", LEN, || {
        simd::sum_blocked_neumaier(black_box(&input))
    });
    measure("sum/dot2_f64", LEN, || {
        dot2(black_box(&input), black_box(&other)).unwrap()
    });
    measure("sum/dot2_f32", LEN, || {
        dot2(black_box(&single), black_box(&other32)).unwrap()
    });
    measure("simd/dot2_f64", LEN, || {
        simd::dot2(black_box(&input), black_box(&other)).unwrap()
    });
    measure("simd/dot2_f32", LEN, || {
        simd::dot2(black_box(&single), black_box(&other32)).unwrap()
    });
    measure("sum/dot2_scalar_f64", LEN, || {
        let mut p = 0.0_f64;
        let mut s = 0.0_f64;

        for (&x, &y) in black_box(&input).iter().zip(black_box(&other)) {
            let (h, r) = broomstick::core::compensated::two_prod(x, y);
            let (np, q) = broomstick::core::compensated::two_sum(p, h);
            p = np;
            s += q + r;
        }

        p + s
    });
    measure("sum/acc_sum_f64", LEN, || {
        broomstick::sum::acc_sum(black_box(&input))
    });
    measure("simd/elem_erf_f64", LEN, || {
        simd::elem::erf_into(black_box(&input), black_box(&mut out)).unwrap();
    });
    measure("simd/elem_tanh_sech2_f64", LEN, || {
        let mut s2 = [0.0_f64; LEN];
        simd::elem::tanh_sech2_into(black_box(&input), black_box(&mut out), black_box(&mut s2))
            .unwrap();
        s2[0]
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
    measure("elem/exp_f32_scalar", LEN, || {
        for (&x, y) in black_box(&single).iter().zip(black_box(&mut out32)) {
            *y = x.exp();
        }
    });
    measure("elem/expm1_f64", LEN, || {
        simd::elem::expm1_into(black_box(&input), black_box(&mut out)).unwrap();
    });
    measure("elem/expm1_f64_scalar", LEN, || {
        for (&x, y) in black_box(&input).iter().zip(black_box(&mut out)) {
            *y = x.exp_m1();
        }
    });
    measure("elem/expm1_f32", LEN, || {
        simd::elem::expm1_into(black_box(&single), black_box(&mut out32)).unwrap();
    });
    measure("elem/expm1_f32_scalar", LEN, || {
        for (&x, y) in black_box(&single).iter().zip(black_box(&mut out32)) {
            *y = x.exp_m1();
        }
    });
    measure("elem/ln_f64", LEN, || {
        simd::elem::ln_into(black_box(&pos64), black_box(&mut out)).unwrap();
    });
    measure("elem/ln_f64_scalar", LEN, || {
        for (&x, y) in black_box(&pos64).iter().zip(black_box(&mut out)) {
            *y = x.ln();
        }
    });
    measure("elem/ln_f32", LEN, || {
        simd::elem::ln_into(black_box(&pos32), black_box(&mut out32)).unwrap();
    });
    measure("elem/ln_f32_scalar", LEN, || {
        for (&x, y) in black_box(&pos32).iter().zip(black_box(&mut out32)) {
            *y = x.ln();
        }
    });
    measure("elem/ln_1p_f64", LEN, || {
        simd::elem::ln_1p_into(black_box(&pos64), black_box(&mut out)).unwrap();
    });
    measure("elem/ln_1p_f64_scalar", LEN, || {
        for (&x, y) in black_box(&pos64).iter().zip(black_box(&mut out)) {
            *y = x.ln_1p();
        }
    });
    measure("elem/ln_1p_f32", LEN, || {
        simd::elem::ln_1p_into(black_box(&pos32), black_box(&mut out32)).unwrap();
    });
    measure("elem/ln_1p_f32_scalar", LEN, || {
        for (&x, y) in black_box(&pos32).iter().zip(black_box(&mut out32)) {
            *y = x.ln_1p();
        }
    });
    measure("elem/sin_cos_f64", LEN, || {
        simd::elem::sin_cos_into(
            black_box(&input),
            black_box(&mut out),
            black_box(&mut cos64),
        )
        .unwrap();
    });
    measure("elem/sin_cos_f64_scalar", LEN, || {
        for ((&x, s), c) in black_box(&input)
            .iter()
            .zip(black_box(&mut out))
            .zip(black_box(&mut cos64))
        {
            let (sv, cv) = x.sin_cos();
            *s = sv;
            *c = cv;
        }
    });
    measure("elem/sin_cos_f32", LEN, || {
        simd::elem::sin_cos_into(
            black_box(&single),
            black_box(&mut out32),
            black_box(&mut cos32),
        )
        .unwrap();
    });
    measure("elem/sin_cos_f32_scalar", LEN, || {
        for ((&x, s), c) in black_box(&single)
            .iter()
            .zip(black_box(&mut out32))
            .zip(black_box(&mut cos32))
        {
            (*s, *c) = x.sin_cos();
        }
    });
    measure("elem/tanh_f64", LEN, || {
        simd::elem::tanh_into(black_box(&input), black_box(&mut out)).unwrap();
    });
    measure("elem/tanh_f64_scalar", LEN, || {
        for (&x, y) in black_box(&input).iter().zip(black_box(&mut out)) {
            *y = x.tanh();
        }
    });
    measure("elem/tanh_f32", LEN, || {
        simd::elem::tanh_into(black_box(&single), black_box(&mut out32)).unwrap();
    });
    measure("elem/tanh_f32_scalar", LEN, || {
        for (&x, y) in black_box(&single).iter().zip(black_box(&mut out32)) {
            *y = x.tanh();
        }
    });
    measure("elem/sqrt_f64", LEN, || {
        simd::elem::sqrt_into(black_box(&pos64), black_box(&mut out)).unwrap();
    });
    measure("elem/sqrt_f64_scalar", LEN, || {
        for (&x, y) in black_box(&pos64).iter().zip(black_box(&mut out)) {
            *y = black_box(x).sqrt();
        }
    });
    measure("elem/sqrt_f32", LEN, || {
        simd::elem::sqrt_into(black_box(&pos32), black_box(&mut out32)).unwrap();
    });
    measure("elem/sqrt_f32_scalar", LEN, || {
        for (&x, y) in black_box(&pos32).iter().zip(black_box(&mut out32)) {
            *y = black_box(x).sqrt();
        }
    });
    measure("elem/recip_sqrt_f64", LEN, || {
        simd::elem::recip_sqrt_into(black_box(&pos64), black_box(&mut out)).unwrap();
    });
    measure("elem/recip_sqrt_f64_scalar", LEN, || {
        for (&x, y) in black_box(&pos64).iter().zip(black_box(&mut out)) {
            *y = 1.0 / black_box(x).sqrt();
        }
    });
    measure("elem/recip_sqrt_f32", LEN, || {
        simd::elem::recip_sqrt_into(black_box(&pos32), black_box(&mut out32)).unwrap();
    });
    measure("elem/recip_sqrt_f32_scalar", LEN, || {
        for (&x, y) in black_box(&pos32).iter().zip(black_box(&mut out32)) {
            *y = 1.0 / black_box(x).sqrt();
        }
    });
    measure("elem/limexp_f64", LEN, || {
        simd::elem::limexp_into(black_box(&pos64), black_box(&mut out), 40.0).unwrap();
    });
    measure("elem/limexp_f64_scalar", LEN, || {
        for (&x, y) in black_box(&pos64).iter().zip(black_box(&mut out)) {
            *y = smooth_exp_lim(x, 40.0);
        }
    });
    measure("elem/limexp_f32", LEN, || {
        simd::elem::limexp_into(black_box(&pos32), black_box(&mut out32), 40.0).unwrap();
    });
    measure("elem/softplus_f64", LEN, || {
        simd::elem::softplus_into(black_box(&input), black_box(&mut out)).unwrap();
    });
    measure("elem/softplus_f64_scalar", LEN, || {
        for (&x, y) in black_box(&input).iter().zip(black_box(&mut out)) {
            *y = x.max(0.0) + (-x.abs()).exp().ln_1p();
        }
    });
    measure("elem/softplus_f32", LEN, || {
        simd::elem::softplus_into(black_box(&single), black_box(&mut out32)).unwrap();
    });
    measure("elem/softplus_f32_scalar", LEN, || {
        for (&x, y) in black_box(&single).iter().zip(black_box(&mut out32)) {
            *y = x.max(0.0) + (-x.abs()).exp().ln_1p();
        }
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

fn odd_tails() {
    let tail_ops = [
        "axpy_f64",
        "fma_f64",
        "affine_f32",
        "fma_f32",
        "all_finite_f64",
        "exp_f64",
        "ln_f64",
        "sin_cos_f64",
        "exp_f32",
        "ln_f32",
        "sin_cos_f32",
    ];

    for &n in &[15usize, 63, 131, 4093] {
        if !tail_ops
            .iter()
            .any(|op| matches_filter(&format!("tail/{op}/{n}")))
        {
            continue;
        }

        let xs64: Vec<f64> = (0..n).map(|i| (i as f64 * 0.013).sin()).collect();
        let ys64: Vec<f64> = (0..n).map(|i| (i as f64 * 0.019).cos()).collect();
        let zs64: Vec<f64> = (0..n).map(|i| (i as f64) * 1e-4).collect();
        let pos64: Vec<f64> = (0..n).map(|i| 0.25 + (i as f64) * 0.01).collect();
        let xs32: Vec<f32> = xs64.iter().map(|&v| v as f32).collect();
        let ys32: Vec<f32> = ys64.iter().map(|&v| v as f32).collect();
        let zs32: Vec<f32> = zs64.iter().map(|&v| v as f32).collect();
        let pos32: Vec<f32> = pos64.iter().map(|&v| v as f32).collect();
        let mut out64 = vec![0.0_f64; n];
        let mut cos64 = vec![0.0_f64; n];
        let mut out32 = vec![0.0_f32; n];
        let mut cos32 = vec![0.0_f32; n];

        measure(&format!("tail/axpy_f64/{n}"), n, || {
            simd::axpy_into(1.5, black_box(&xs64), black_box(&mut out64)).unwrap();
        });
        measure(&format!("tail/fma_f64/{n}"), n, || {
            simd::fma_into(
                black_box(&xs64),
                black_box(&ys64),
                black_box(&zs64),
                black_box(&mut out64),
            )
            .unwrap();
        });
        measure(&format!("tail/affine_f32/{n}"), n, || {
            simd::affine_into(black_box(&xs32), black_box(&mut out32), 1.8, 32.0).unwrap();
        });
        measure(&format!("tail/fma_f32/{n}"), n, || {
            simd::fma_into(
                black_box(&xs32),
                black_box(&ys32),
                black_box(&zs32),
                black_box(&mut out32),
            )
            .unwrap();
        });
        measure(&format!("tail/all_finite_f64/{n}"), n, || {
            simd::all_finite(black_box(&xs64))
        });
        measure(&format!("tail/exp_f64/{n}"), n, || {
            simd::elem::exp_into(black_box(&xs64), black_box(&mut out64)).unwrap();
        });
        measure(&format!("tail/ln_f64/{n}"), n, || {
            simd::elem::ln_into(black_box(&pos64), black_box(&mut out64)).unwrap();
        });
        measure(&format!("tail/sin_cos_f64/{n}"), n, || {
            simd::elem::sin_cos_into(
                black_box(&xs64),
                black_box(&mut out64),
                black_box(&mut cos64),
            )
            .unwrap();
        });
        measure(&format!("tail/exp_f32/{n}"), n, || {
            simd::elem::exp_into(black_box(&xs32), black_box(&mut out32)).unwrap();
        });
        measure(&format!("tail/ln_f32/{n}"), n, || {
            simd::elem::ln_into(black_box(&pos32), black_box(&mut out32)).unwrap();
        });
        measure(&format!("tail/sin_cos_f32/{n}"), n, || {
            simd::elem::sin_cos_into(
                black_box(&xs32),
                black_box(&mut out32),
                black_box(&mut cos32),
            )
            .unwrap();
        });
    }
}

fn streaming_dram() {
    const N64: usize = 8 * 1024 * 1024;
    const N32: usize = 16 * 1024 * 1024;

    // 64 MiB per slice (8M x f64, 16M x f32) exceeds 96 MiB L3 / 2 and stresses DDR5 RFO traffic.
    let stream_names = [
        "stream/scale_f64_64m",
        "stream/affine_f64_64m",
        "stream/abs_f64_64m",
        "stream/clamp_f64_64m",
        "stream/axpy_f64_64m",
        "stream/axpby_f64_64m",
        "stream/fma_f64_64m",
        "stream/sqrt_f64_64m",
        "stream/exp_f64_64m",
        "stream/scale_f32_64m",
        "stream/fma_f32_64m",
        "stream/sqrt_f32_64m",
        "stream/exp_f32_64m",
    ];

    if !stream_names.iter().any(|n| matches_filter(n)) {
        return;
    }

    {
        let a: Vec<f64> = (0..N64)
            .map(|i| 0.25 + ((i & 1023) as f64) * 0.001)
            .collect();
        let b: Vec<f64> = (0..N64).map(|i| 1.5 - ((i & 511) as f64) * 0.002).collect();
        let c: Vec<f64> = (0..N64).map(|i| ((i & 255) as f64) * 1e-3).collect();
        let mut dst = vec![0.0_f64; N64];

        measure("stream/scale_f64_64m", N64, || {
            simd::scale_into(black_box(&a), black_box(&mut dst), 1.8).unwrap();
        });
        measure("stream/affine_f64_64m", N64, || {
            simd::affine_into(black_box(&a), black_box(&mut dst), 1.8, 32.0).unwrap();
        });
        measure("stream/abs_f64_64m", N64, || {
            simd::abs_into(black_box(&a), black_box(&mut dst)).unwrap();
        });
        measure("stream/clamp_f64_64m", N64, || {
            simd::clamp_into(black_box(&a), black_box(&mut dst), 0.3, 1.0).unwrap();
        });
        measure("stream/axpy_f64_64m", N64, || {
            simd::axpy_into(1.5, black_box(&a), black_box(&mut dst)).unwrap();
        });
        measure("stream/axpby_f64_64m", N64, || {
            simd::axpby_into(1.5, black_box(&a), -0.5, black_box(&b), black_box(&mut dst)).unwrap();
        });
        measure("stream/fma_f64_64m", N64, || {
            simd::fma_into(
                black_box(&a),
                black_box(&b),
                black_box(&c),
                black_box(&mut dst),
            )
            .unwrap();
        });
        measure("stream/sqrt_f64_64m", N64, || {
            simd::elem::sqrt_into(black_box(&a), black_box(&mut dst)).unwrap();
        });
        measure("stream/exp_f64_64m", N64, || {
            simd::elem::exp_into(black_box(&a), black_box(&mut dst)).unwrap();
        });
    }

    {
        let a: Vec<f32> = (0..N32)
            .map(|i| 0.25 + ((i & 1023) as f32) * 0.001)
            .collect();
        let b: Vec<f32> = (0..N32).map(|i| 1.5 - ((i & 511) as f32) * 0.002).collect();
        let c: Vec<f32> = (0..N32).map(|i| ((i & 255) as f32) * 1e-3).collect();
        let mut dst = vec![0.0_f32; N32];

        measure("stream/scale_f32_64m", N32, || {
            simd::scale_into(black_box(&a), black_box(&mut dst), 1.8).unwrap();
        });
        measure("stream/fma_f32_64m", N32, || {
            simd::fma_into(
                black_box(&a),
                black_box(&b),
                black_box(&c),
                black_box(&mut dst),
            )
            .unwrap();
        });
        measure("stream/sqrt_f32_64m", N32, || {
            simd::elem::sqrt_into(black_box(&a), black_box(&mut dst)).unwrap();
        });
        measure("stream/exp_f32_64m", N32, || {
            simd::elem::exp_into(black_box(&a), black_box(&mut dst)).unwrap();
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

fn bench_stencil_8<T: Elementary<Real = f64>>(x: &[T], out: &mut [T]) {
    let n = x.len();

    for (i, dst) in out.iter_mut().enumerate().take(n) {
        let lo = i.saturating_sub(3);
        let hi = (i + 4).min(n - 1);
        let mut acc = T::ZERO;

        for (offset, &xj) in x[lo..=hi].iter().enumerate() {
            let w = 0.15 * (offset as f64 + 1.0);
            let term = (xj * T::from_real(w)).sin() + (xj * xj + T::from_real(1.0)).sqrt().ln();
            acc += term / (T::from_real(2.0) + xj.tanh());
        }

        *dst = acc;
    }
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

    // BS31: Forward-over-reverse HVP (`hvp_into`) on 64-D Rosenbrock.
    let n_hvp = 64_usize;
    let x_hvp: Vec<f64> = (0..n_hvp).map(|i| -0.6 + 0.03 * (i as f64)).collect();
    let v_hvp: Vec<f64> = (0..n_hvp).map(|i| ((i as f64) * 0.37).sin()).collect();
    let mut hvp_ws = HvpWorkspace::<f64>::with_capacity(n_hvp * 24);
    let mut hvp_out = vec![0.0_f64; n_hvp];

    measure("diff/hvp_rosenbrock_64", n_hvp, || {
        hvp_into(
            &mut hvp_ws,
            black_box(&x_hvp),
            black_box(&v_hvp),
            |tape, vars| {
                let mut sum = tape.constant(Dual::constant(0.0));

                for i in 0..(vars.len() - 1) {
                    let d = vars[i + 1] - vars[i] * vars[i];
                    let o = 1.0 - vars[i];
                    sum += d * d * 100.0 + o * o;
                }

                sum
            },
            black_box(&mut hvp_out),
        )
        .unwrap()
    });

    // BS31: 8-color nonlinear sparse Jacobian (N = 256) scalar Dual vs DualBatch<f64, 8>.
    let n_jac = 256_usize;
    let mut triplets = Vec::with_capacity(n_jac * 8);

    for i in 0..n_jac {
        let lo = i.saturating_sub(3);
        let hi = (i + 4).min(n_jac - 1);

        for j in lo..=hi {
            triplets.push((i, j));
        }
    }

    let jac_pat = SparsityPattern::from_triplets(n_jac, n_jac, &triplets).unwrap();
    let jac_col = color_jacobian_columns(&jac_pat);
    let x_jac: Vec<f64> = (0..n_jac).map(|i| -0.8 + 0.006 * (i as f64)).collect();
    let mut jac_vals_scalar = vec![0.0_f64; jac_pat.nnz()];
    let mut jac_vals_batch = vec![0.0_f64; jac_pat.nnz()];
    let mut jac_ws = SparseJacobianWorkspace::<f64, 8>::new(n_jac, n_jac);

    measure("diff/sparse_jac_8color_scalar", jac_pat.nnz(), || {
        sparse_jacobian_forward_into(
            &jac_pat,
            &jac_col,
            black_box(&x_jac),
            bench_stencil_8,
            black_box(&mut jac_vals_scalar),
        )
        .unwrap();
    });

    measure("diff/sparse_jac_8color_batch8", jac_pat.nnz(), || {
        sparse_jacobian_forward_batched_into(
            &jac_pat,
            &jac_col,
            black_box(&x_jac),
            bench_stencil_8::<DualBatch<f64, 8>>,
            &mut jac_ws,
            black_box(&mut jac_vals_batch),
        )
        .unwrap();
    });
}

fn intervals() {
    let a = Interval::<f64>::from_bounds(-1.25, 2.5).unwrap();
    let b = Interval::<f64>::from_bounds(0.5, 1.5).unwrap();

    measure("interval/add", 1, || black_box(a) + black_box(b));
    measure("interval/multiply", 1, || black_box(a) * black_box(b));
    measure("interval/divide", 1, || {
        black_box(a).checked_div(black_box(b)).unwrap()
    });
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

    measure("interval/add_into", LEN, || {
        interval::add_into(black_box(&lhs), black_box(&rhs), black_box(&mut out)).unwrap();
    });
    measure("interval/sub_into", LEN, || {
        interval::sub_into(black_box(&lhs), black_box(&rhs), black_box(&mut out)).unwrap();
    });
    measure("interval/mul_into", LEN, || {
        interval::mul_into(black_box(&lhs), black_box(&rhs), black_box(&mut out)).unwrap();
    });
    measure("interval/checked_div_into", LEN, || {
        interval::checked_div_into(black_box(&lhs), black_box(&rhs), black_box(&mut out)).unwrap();
    });
    measure("interval/dot", LEN, || {
        interval::dot(black_box(&lhs), black_box(&rhs)).unwrap()
    });

    let a32 = Interval::<f32>::from_bounds(-1.25, 2.5).unwrap();
    let b32 = Interval::<f32>::from_bounds(0.5, 1.5).unwrap();
    let lhs32 = vec![a32; LEN];
    let rhs32 = vec![b32; LEN];
    let mut out32 = vec![Interval::empty(); LEN];

    measure("interval/mul_into_f32", LEN, || {
        interval::mul_into(black_box(&lhs32), black_box(&rhs32), black_box(&mut out32)).unwrap();
    });

    let gemm_m = 16;
    let mat_a = vec![a; gemm_m * gemm_m];
    let mat_b = vec![b; gemm_m * gemm_m];
    let mut mat_c = vec![Interval::ZERO; gemm_m * gemm_m];

    measure("interval/gemm_16", gemm_m * gemm_m * gemm_m, || {
        let va = MatrixView::from_row_major(black_box(&mat_a), gemm_m, gemm_m).unwrap();
        let vb = MatrixView::from_row_major(black_box(&mat_b), gemm_m, gemm_m).unwrap();
        let vc = MatrixViewMut::from_row_major(black_box(&mut mat_c), gemm_m, gemm_m).unwrap();
        interval::gemm(va, vb, vc).unwrap();
    });
    measure("interval/add_into_scalar", LEN, || {
        for ((&x, &y), o) in black_box(&lhs)
            .iter()
            .zip(black_box(&rhs))
            .zip(black_box(&mut out))
        {
            *o = x + y;
        }
    });
    measure("interval/mul_into_scalar", LEN, || {
        for ((&x, &y), o) in black_box(&lhs)
            .iter()
            .zip(black_box(&rhs))
            .zip(black_box(&mut out))
        {
            *o = x * y;
        }
    });
    measure("interval/dot_scalar", LEN, || {
        black_box(&lhs)
            .iter()
            .zip(black_box(&rhs))
            .fold(Interval::ZERO, |acc, (&x, &y)| acc + x * y)
    });
    measure("interval/gemm_16_scalar", gemm_m * gemm_m * gemm_m, || {
        let va = MatrixView::from_row_major(black_box(&mat_a), gemm_m, gemm_m).unwrap();
        let vb = MatrixView::from_row_major(black_box(&mat_b), gemm_m, gemm_m).unwrap();
        let mut vc = MatrixViewMut::from_row_major(black_box(&mut mat_c), gemm_m, gemm_m).unwrap();

        for r in 0..gemm_m {
            for c in 0..gemm_m {
                let mut acc = Interval::ZERO;

                for k in 0..gemm_m {
                    acc += va[(r, k)] * vb[(k, c)];
                }

                vc[(r, c)] = acc;
            }
        }
    });

    let pvt_d = 500_usize;
    let pvt_doms: Vec<Interval<f64>> = (0..pvt_d)
        .map(|i| {
            let nom = 1.0 + 0.002 * ((i % 25) as f64);
            Interval::from_bounds(nom - 0.015, nom + 0.015).unwrap()
        })
        .collect();

    measure("interval/affine_500d", pvt_d, || {
        let vars = interval::AffineForm::from_box(black_box(&pvt_doms)).unwrap();
        let mut s1 = interval::AffineForm::constant(0.0_f64).unwrap();
        let mut s2 = interval::AffineForm::constant(0.0_f64).unwrap();
        let mut scratch = interval::AffineForm::constant(0.0_f64).unwrap();
        let mut sum_buf = interval::AffineForm::constant(0.0_f64).unwrap();

        for (i, v) in vars.iter().enumerate() {
            let w = 1.0 / (pvt_d as f64) * (1.0 + 0.3 * ((i % 7) as f64 - 3.0) / 3.0);
            let u = 1.0 / (pvt_d as f64) * (1.0 + 0.2 * (((i * 3) % 5) as f64 - 2.0) / 2.0);
            v.scale_into(w, &mut scratch).unwrap();
            s1.add_into(&scratch, &mut sum_buf);
            core::mem::swap(&mut s1, &mut sum_buf);
            v.scale_into(u, &mut scratch).unwrap();
            s2.add_into(&scratch, &mut sum_buf);
            core::mem::swap(&mut s2, &mut sum_buf);
        }

        let num = &s1 - &s2.scale(0.85).unwrap();
        let den = s1.scale(0.01).unwrap().add_interval(Interval::ONE);
        let t1 = num.div(&den).unwrap();
        let t2 = s2
            .scale(0.002)
            .unwrap()
            .add_interval(Interval::ONE)
            .sqrt()
            .unwrap()
            .scale(0.25)
            .unwrap();
        (&t1 + &t2).interval_bounds()
    });
}

fn ehvi() {
    let ehvi_names = [
        "ehvi/2d_uncached_p50",
        "ehvi/2d_cached_p50",
        "ehvi/2d_cached_grad_p50",
        "ehvi/3d_uncached_p50",
        "ehvi/3d_cached_p50",
        "ehvi/3d_cached_grad_p50",
        "ehvi/3d_uncached_p200",
        "ehvi/3d_cached_p200",
        "ehvi/3d_cached_grad_p200",
        "ehvi/3d_qnehvi_ws_p50_q4",
    ];

    if !ehvi_names.iter().any(|n| matches_filter(n)) {
        return;
    }

    let front_2d: Vec<[f64; 2]> = (0..50)
        .map(|i| {
            let t = (i as f64 + 0.5) / 50.0;
            [0.2 + 2.0 * t, 0.2 + 2.0 * (1.0 - t).sqrt()]
        })
        .collect();
    let ref_2d = [3.0, 3.0];
    let senses_2d = [ObjectiveSense::Minimize, ObjectiveSense::Minimize];
    let cache_2d = Ehvi2dCache::new(&front_2d, ref_2d, senses_2d).unwrap();
    let mean_2d = [0.85, 0.95];
    let std_2d = [0.22, 0.25];

    measure("ehvi/2d_uncached_p50", 1, || {
        ehvi_2d(
            black_box(mean_2d),
            black_box(std_2d),
            black_box(&front_2d),
            ref_2d,
            senses_2d,
        )
        .unwrap()
    });
    measure("ehvi/2d_cached_p50", 1, || {
        cache_2d
            .evaluate(black_box(mean_2d), black_box(std_2d))
            .unwrap()
    });
    measure("ehvi/2d_cached_grad_p50", 1, || {
        cache_2d
            .evaluate_with_gradient(black_box(mean_2d), black_box(std_2d))
            .unwrap()
    });

    let make_front_3d = |p: usize| -> Vec<[f64; 3]> {
        let mut sobol = Sobol::new(2).unwrap();
        sobol.seek(1);
        let mut uv = [0.0_f64; 2];
        let mut out = Vec::with_capacity(p);

        for _ in 0..p {
            sobol.next_into(&mut uv).unwrap();
            let a = uv[0] * core::f64::consts::FRAC_PI_2;
            let b = uv[1] * core::f64::consts::FRAC_PI_2;
            // Quarter-sphere Pareto surface: all points strictly non-dominated!
            out.push([a.cos() * b.cos(), a.cos() * b.sin(), a.sin()]);
        }

        out
    };

    let ref_3d = [0.0, 0.0, 0.0];
    let senses_3d = [
        ObjectiveSense::Maximize,
        ObjectiveSense::Maximize,
        ObjectiveSense::Maximize,
    ];
    let mean_3d = [0.65, 0.65, 0.65];
    let std_3d = [0.18, 0.18, 0.18];

    let front_3d_50 = make_front_3d(50);
    let cache_3d_50 = Ehvi3dCache::new(&front_3d_50, ref_3d, senses_3d).unwrap();

    measure("ehvi/3d_uncached_p50", 1, || {
        ehvi_3d(
            black_box(mean_3d),
            black_box(std_3d),
            black_box(&front_3d_50),
            ref_3d,
            senses_3d,
        )
        .unwrap()
    });
    measure("ehvi/3d_cached_p50", 1, || {
        cache_3d_50
            .evaluate(black_box(mean_3d), black_box(std_3d))
            .unwrap()
    });
    measure("ehvi/3d_cached_grad_p50", 1, || {
        cache_3d_50
            .evaluate_with_gradient(black_box(mean_3d), black_box(std_3d))
            .unwrap()
    });

    let front_3d_200 = make_front_3d(200);
    let cache_3d_200 = Ehvi3dCache::new(&front_3d_200, ref_3d, senses_3d).unwrap();

    measure("ehvi/3d_uncached_p200", 1, || {
        ehvi_3d(
            black_box(mean_3d),
            black_box(std_3d),
            black_box(&front_3d_200),
            ref_3d,
            senses_3d,
        )
        .unwrap()
    });
    measure("ehvi/3d_cached_p200", 1, || {
        cache_3d_200
            .evaluate(black_box(mean_3d), black_box(std_3d))
            .unwrap()
    });
    measure("ehvi/3d_cached_grad_p200", 1, || {
        cache_3d_200
            .evaluate_with_gradient(black_box(mean_3d), black_box(std_3d))
            .unwrap()
    });

    let mut qws = QnehviWorkspace::new(3, 4, 64, 0xCAFE_BABE).unwrap();
    let q_means = [
        [0.62, 0.68, 0.60],
        [0.70, 0.58, 0.66],
        [0.55, 0.72, 0.64],
        [0.64, 0.64, 0.72],
    ];
    let q_stds = [[0.18, 0.18, 0.18]; 4];

    measure("ehvi/3d_qnehvi_ws_p50_q4", 64, || {
        cache_3d_50
            .qnehvi_with_workspace(black_box(&q_means), black_box(&q_stds), black_box(&mut qws))
            .unwrap()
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

fn qmc_and_gek() {
    const DIM: usize = 8;
    const N_GP: usize = 64;
    const N_GEK: usize = 32;
    const DIM_4D: usize = 4;

    let mut sobol = Sobol::new(32).unwrap();
    let mut sobol_scr = Sobol::with_scramble(32, 0x1234_5678).unwrap();
    let mut sobol_fixed = SobolFixed::<16>::new().unwrap();
    let mut owen = OwenSobol::new(32, 0xCAFE_BABE).unwrap();
    let mut pt32 = [0.0_f64; 32];

    measure("qmc/sobol_32d", 256, || {
        for _ in 0..256 {
            sobol.next_into(black_box(&mut pt32)).unwrap();
            black_box(&pt32);
        }
    });

    measure("qmc/sobol_32d_scrambled", 256, || {
        for _ in 0..256 {
            sobol_scr.next_into(black_box(&mut pt32)).unwrap();
            black_box(&pt32);
        }
    });

    measure("qmc/sobol_fixed_16d", 256, || {
        for _ in 0..256 {
            black_box(sobol_fixed.next_point());
        }
    });

    measure("qmc/owen_sobol_32d", 256, || {
        for _ in 0..256 {
            owen.next_into(black_box(&mut pt32)).unwrap();
            black_box(&pt32);
        }
    });

    let mut sobol8 = Sobol::new(8).unwrap();
    let mut owen8 = OwenSobol::new(8, 0xBEEF_CAFE_u64).unwrap();
    let mut pt8 = [0.0_f64; 8];

    measure("stats/sobol_8d", LEN, || {
        sobol8.seek(0);

        for _ in 0..LEN {
            sobol8.next_into(black_box(&mut pt8)).unwrap();
            black_box(&pt8);
        }
    });

    measure("stats/owen_sobol_8d", LEN, || {
        owen8.seek(0);

        for _ in 0..LEN {
            owen8.next_into(black_box(&mut pt8)).unwrap();
            black_box(&pt8);
        }
    });

    let mut q_gen = Sobol::new(DIM).unwrap();
    let mut pts_gp_owned = Vec::with_capacity(N_GP);
    let mut vals_gp = Vec::with_capacity(N_GP);

    for _ in 0..N_GP {
        let mut p = vec![0.0_f64; DIM];
        q_gen.next_into(&mut p).unwrap();
        let v: f64 = p
            .iter()
            .enumerate()
            .map(|(i, &x)| ((i + 1) as f64 * x).sin())
            .sum();
        pts_gp_owned.push(p);
        vals_gp.push(v);
    }

    let pts_gp_refs: Vec<&[f64]> = pts_gp_owned.iter().map(Vec::as_slice).collect();
    let ard_ls = vec![0.45, 0.55, 0.65, 0.75, 0.5, 0.6, 0.7, 0.8];
    let gp = GaussianProcess::fit(
        &pts_gp_refs,
        &vals_gp,
        GpKernel::ArdMatern52 {
            length_scales: ard_ls.clone(),
            variance: 1.2,
        },
        1e-6,
    )
    .unwrap();

    let mut grads_owned = Vec::with_capacity(N_GEK);

    for p in &pts_gp_owned[..N_GEK] {
        let g: Vec<f64> = p
            .iter()
            .enumerate()
            .map(|(i, &x)| ((i + 1) as f64) * ((i + 1) as f64 * x).cos())
            .collect();
        grads_owned.push(g);
    }

    let pts_gek_refs: Vec<&[f64]> = pts_gp_owned[..N_GEK].iter().map(Vec::as_slice).collect();
    let grads_refs: Vec<&[f64]> = grads_owned.iter().map(Vec::as_slice).collect();
    let gek = GradientEnhancedGp::fit(
        &pts_gek_refs,
        &vals_gp[..N_GEK],
        &grads_refs,
        GpKernel::ArdMatern52 {
            length_scales: ard_ls,
            variance: 1.2,
        },
        1e-6,
        1e-6,
    )
    .unwrap();

    let query = [0.31_f64, 0.62, 0.19, 0.77, 0.44, 0.58, 0.82, 0.25];

    measure("gp/predict_mean_8d_64n", 1, || {
        gp.predict_mean(black_box(&query)).unwrap()
    });
    measure("gp/predict_8d_64n", 1, || {
        gp.predict(black_box(&query)).unwrap()
    });
    measure("gek/predict_mean_8d_32n", 1, || {
        gek.predict_mean(black_box(&query)).unwrap()
    });
    measure("gek/predict_8d_32n", 1, || {
        gek.predict(black_box(&query)).unwrap()
    });

    // 4D Gradient-Enhanced Kriging (32 sites -> 160x160 block Cholesky system).
    let mut seq4 = Sobol::new(DIM_4D).unwrap();
    seq4.seek(1);

    let mut site_buf4 = Vec::with_capacity(N_GEK);
    let mut values4 = Vec::with_capacity(N_GEK);
    let mut grad_buf4 = Vec::with_capacity(N_GEK);

    for _ in 0..N_GEK {
        let mut p = [0.0_f64; DIM_4D];
        seq4.next_into(&mut p).unwrap();
        let x: [f64; DIM_4D] = std::array::from_fn(|d| 2.0 * p[d] - 1.0);
        let y = x[0].sin() * x[1].cos() + 0.5 * (x[2] * x[3]).exp();
        let g = [
            x[0].cos() * x[1].cos(),
            -x[0].sin() * x[1].sin(),
            0.5 * x[3] * (x[2] * x[3]).exp(),
            0.5 * x[2] * (x[2] * x[3]).exp(),
        ];
        site_buf4.push(x);
        values4.push(y);
        grad_buf4.push(g);
    }

    let site_refs4: Vec<&[f64]> = site_buf4.iter().map(|p| p.as_slice()).collect();
    let grad_refs4: Vec<&[f64]> = grad_buf4.iter().map(|g| g.as_slice()).collect();
    let gek4 = GradientEnhancedGp::fit(
        &site_refs4,
        &values4,
        &grad_refs4,
        GpKernel::Matern52 {
            length_scale: 1.2,
            variance: 1.0,
        },
        1e-8,
        1e-8,
    )
    .unwrap();
    let query4 = [0.15_f64, -0.35, 0.42, -0.18];

    measure("gp/gek_predict_4d_32", 1, || {
        gek4.predict(black_box(&query4)).unwrap()
    });
    measure("gp/gek_predict_grad_4d_32", 1, || {
        gek4.predict_with_gradient(black_box(&query4)).unwrap()
    });
}

fn views() {
    let n = 64usize;
    let elems = n * n;

    let src_buf: CacheLine128Buf<f64> =
        AlignedBuf::try_from_fn(elems, |i| (i as f64) * 0.25 + 1.0).unwrap();
    let mut dst_buf: CacheLine128Buf<f64> = AlignedBuf::try_zeroed(elems).unwrap();

    measure("views/copy_from_contiguous", elems, || {
        let src = MatrixView::from_row_major(black_box(&src_buf), n, n).unwrap();
        let mut dst = MatrixViewMut::from_row_major(black_box(&mut dst_buf), n, n).unwrap();
        dst.copy_from(src).unwrap();
    });

    measure("views/copy_from_scalar_ref", elems, || {
        let src = MatrixView::from_row_major(black_box(&src_buf), n, n).unwrap();
        let mut dst = MatrixViewMut::from_row_major(black_box(&mut dst_buf), n, n).unwrap();

        for (o, i) in dst.iter_mut().zip(src.iter()) {
            *o = *i;
        }
    });

    measure("views/copy_from_col_major", elems, || {
        let src = MatrixView::from_col_major(black_box(&src_buf), n, n).unwrap();
        let mut dst = MatrixViewMut::from_col_major(black_box(&mut dst_buf), n, n).unwrap();
        dst.copy_from(src).unwrap();
    });

    measure("views/copy_from_col_scalar", elems, || {
        let src = MatrixView::from_col_major(black_box(&src_buf), n, n).unwrap();
        let mut dst = MatrixViewMut::from_col_major(black_box(&mut dst_buf), n, n).unwrap();

        for (o, i) in dst.iter_mut().zip(src.iter()) {
            *o = *i;
        }
    });

    let pn = 128usize;
    let padded = MatrixLayout::row_major_byte_aligned::<f64>(pn, pn - 3, 128).unwrap();
    let padded_src: CacheLine128Buf<f64> =
        AlignedBuf::try_from_fn(padded.buffer_len(), |i| (i as f64) * 0.5).unwrap();
    let mut padded_dst: CacheLine128Buf<f64> = AlignedBuf::try_zeroed(padded.buffer_len()).unwrap();

    measure("views/copy_from_padded_ld", pn * (pn - 3), || {
        let src = padded.view(black_box(&padded_src)).unwrap();
        let mut dst = padded.view_mut(black_box(&mut padded_dst)).unwrap();
        dst.copy_from(src).unwrap();
    });

    measure("views/copy_from_padded_scalar", pn * (pn - 3), || {
        let src = padded.view(black_box(&padded_src)).unwrap();
        let mut dst = padded.view_mut(black_box(&mut padded_dst)).unwrap();

        for (o, i) in dst.iter_mut().zip(src.iter()) {
            *o = *i;
        }
    });

    let aosoa_layout = AoSoALayout::<8>::aligned(512, 4, 32).unwrap();
    let mut aosoa_buf: CacheLine128Buf<f64> =
        AlignedBuf::try_zeroed(aosoa_layout.buffer_len()).unwrap();

    measure("views/aosoa_pack_512x4", 512 * 4, || {
        let src = MatrixView::from_row_major(black_box(&src_buf[..512 * 4]), 512, 4).unwrap();
        let mut dst = AoSoAViewMut::from_layout(black_box(&mut aosoa_buf), aosoa_layout).unwrap();
        dst.pack_from_matrix(src).unwrap();
    });
}

struct BenchBratuSolver {
    n: usize,
    h2: f64,
    diag: Vec<f64>,
    c_prime: Vec<f64>,
    d_prime: Vec<f64>,
}

impl BenchBratuSolver {
    fn new(n: usize) -> Self {
        let h = 1.0 / ((n + 1) as f64);

        Self {
            n,
            h2: h * h,
            diag: vec![0.0_f64; n],
            c_prime: vec![0.0_f64; n],
            d_prime: vec![0.0_f64; n],
        }
    }
}

impl roots::BorderedLinearSolver for BenchBratuSolver {
    fn prepare(&mut self, x: &[f64], lambda: f64, fl_out: &mut [f64]) -> bool {
        let n = self.n;

        for i in 0..n {
            let eu = x[i].exp();
            fl_out[i] = self.h2 * eu;
            self.diag[i] = -2.0 + self.h2 * lambda * eu;
        }

        self.c_prime[0] = 1.0 / self.diag[0];

        for i in 1..n {
            let denom = self.diag[i] - self.c_prime[i - 1];
            self.diag[i] = denom;
            self.c_prime[i] = if i + 1 < n { 1.0 / denom } else { 0.0 };
        }

        true
    }

    fn solve(&mut self, rhs: &[f64], sol: &mut [f64]) -> bool {
        let n = self.n;
        self.d_prime[0] = rhs[0] / self.diag[0];

        for i in 1..n {
            self.d_prime[i] = (rhs[i] - self.d_prime[i - 1]) / self.diag[i];
        }

        sol[n - 1] = self.d_prime[n - 1];

        for i in (0..(n - 1)).rev() {
            sol[i] = self.d_prime[i] - self.c_prime[i] * sol[i + 1];
        }

        true
    }
}

fn bs32_benchmarks() {
    let names = [
        "bs32/sobol64_1024d_batch64",
        "bs32/sobol32_1024d_batch64",
        "bs32/rank1_lattice_1024d_batch64",
        "bs32/interlaced_lattice_64d_batch64",
        "bs32/gp_append_obs_n1000",
        "bs32/gp_full_fit_n1000",
        "bs32/sparse_gp_fitc_n5000_m64",
        "bs32/sparse_gp_predict_m64",
        "bs32/filon_cc_w1e4_n24",
        "bs32/levin_w1e4_n24",
        "bs32/golub_welsch_hermite_32",
        "bs32/broyden_fd_inv_64",
        "bs32/lbroyden_5000",
        "bs32/continuation_sparse_10k_step",
    ];

    if !names.iter().any(|n| matches_filter(n)) {
        return;
    }

    // 1. 1024D Sobol64 / Sobol32 / Rank1Lattice / InterlacedLattice batch generation.
    let mut sob64 = Sobol64::new(1024).unwrap();
    let mut sob32 = Sobol::new(1024).unwrap();
    let mut lat1024 = Rank1Lattice::with_shift(1024, 1 << 20, 42).unwrap();
    let mut ilat64 = InterlacedLattice::new(64, 14, 2).unwrap();
    let mut buf_1024 = vec![0.0_f64; 64 * 1024];
    let mut buf_64 = vec![0.0_f64; 64 * 64];

    measure("bs32/sobol64_1024d_batch64", 64, || {
        sob64.next_batch_into(black_box(&mut buf_1024)).unwrap()
    });
    measure("bs32/sobol32_1024d_batch64", 64, || {
        sob32.next_batch_into(black_box(&mut buf_1024)).unwrap()
    });
    measure("bs32/rank1_lattice_1024d_batch64", 64, || {
        lat1024.next_batch_into(black_box(&mut buf_1024)).unwrap()
    });
    measure("bs32/interlaced_lattice_64d_batch64", 64, || {
        ilat64.next_batch_into(black_box(&mut buf_64)).unwrap()
    });

    // 2. Sequential GaussianProcess::append_observation vs full refit at n = 1,000.
    if matches_filter("bs32/gp_append_obs_n1000") || matches_filter("bs32/gp_full_fit_n1000") {
        let n_gp = 1000_usize;
        let mut s_gp = Sobol64::new(3).unwrap();
        let mut raw_pts = vec![0.0_f64; (n_gp + 1) * 3];
        s_gp.next_batch_into(&mut raw_pts).unwrap();

        let pts_owned: Vec<[f64; 3]> = raw_pts.as_chunks::<3>().0.to_vec();
        let vals: Vec<f64> = pts_owned
            .iter()
            .map(|p| (2.0 * p[0]).sin() + (1.5 * p[1]).cos() + 0.3 * p[2])
            .collect();
        let refs_n: Vec<&[f64]> = pts_owned[..n_gp].iter().map(|p| p.as_slice()).collect();
        let refs_np1: Vec<&[f64]> = pts_owned.iter().map(|p| p.as_slice()).collect();
        let kernel = GpKernel::Matern52 {
            length_scale: 0.7,
            variance: 1.0,
        };
        let base_gp = GaussianProcess::fit(&refs_n, &vals[..n_gp], kernel.clone(), 1e-3).unwrap();

        measure("bs32/gp_append_obs_n1000", 1, || {
            let mut gp_clone = base_gp.clone();
            gp_clone
                .append_observation(black_box(&pts_owned[n_gp]), black_box(vals[n_gp]))
                .unwrap();
            gp_clone.len()
        });

        measure("bs32/gp_full_fit_n1000", 1, || {
            GaussianProcess::fit(black_box(&refs_np1), black_box(&vals), kernel.clone(), 1e-3)
                .unwrap()
                .len()
        });
    }

    // 3. SparseGp (FITC) fit at n = 5,000, m = 64 and O(m^2) predict.
    if matches_filter("bs32/sparse_gp_fitc_n5000_m64")
        || matches_filter("bs32/sparse_gp_predict_m64")
    {
        let n_sgp = 5000_usize;
        let m_sgp = 64_usize;
        let mut s_sgp = Sobol64::new(2).unwrap();
        let mut raw = vec![0.0_f64; n_sgp * 2];
        s_sgp.next_batch_into(&mut raw).unwrap();
        let pts: Vec<[f64; 2]> = raw.as_chunks::<2>().0.to_vec();
        let vals: Vec<f64> = pts
            .iter()
            .map(|p| (2.0 * p[0]).sin() * (1.5 * p[1]).cos())
            .collect();
        let pt_refs: Vec<&[f64]> = pts.iter().map(|p| p.as_slice()).collect();
        let ind = select_inducing_farthest(&pt_refs, m_sgp).unwrap();
        let ind_refs: Vec<&[f64]> = ind.iter().map(Vec::as_slice).collect();
        let kernel = GpKernel::Matern52 {
            length_scale: 0.6,
            variance: 1.0,
        };

        measure("bs32/sparse_gp_fitc_n5000_m64", n_sgp, || {
            SparseGp::fit(
                black_box(&pt_refs),
                black_box(&vals),
                black_box(&ind_refs),
                kernel.clone(),
                1e-3,
                SparseGpMethod::Fitc,
            )
            .unwrap()
            .num_inducing()
        });

        let sgp = SparseGp::fit(
            &pt_refs,
            &vals,
            &ind_refs,
            kernel,
            1e-3,
            SparseGpMethod::Fitc,
        )
        .unwrap();
        let mut ws = sgp.new_workspace();
        let q = [0.37_f64, 0.61];

        measure("bs32/sparse_gp_predict_m64", 1, || {
            sgp.predict_with_workspace(black_box(&q), black_box(&mut ws))
                .unwrap()
        });
    }

    // 4. Filon-Clenshaw-Curtis & Levin at omega = 10^4 + Golub-Welsch Gauss-Hermite.
    measure("bs32/filon_cc_w1e4_n24", 1, || {
        filon_clenshaw_curtis(f64::exp, black_box(0.0), 1.0, black_box(1e4), 24).unwrap()
    });
    measure("bs32/levin_w1e4_n24", 1, || {
        levin_collocation(
            f64::exp,
            f64::exp,
            f64::exp,
            black_box(0.0),
            1.0,
            black_box(1e4),
            24,
        )
        .unwrap()
    });
    measure("bs32/golub_welsch_hermite_32", 32, || {
        gauss_hermite_rule(black_box(32)).unwrap().len()
    });

    // 5. Fixed single-LU fd_inverse_jacobian inside Broyden at n = 64.
    measure("bs32/broyden_fd_inv_64", 64, || {
        let n = 64_usize;
        let mut x = [0.0_f64; 64];
        roots::broyden_solve(
            black_box(&mut x),
            roots::BroydenOptions::default()
                .with_tol(1e-10)
                .with_max_iterations(30),
            |v, out| {
                for i in 0..n {
                    let left = if i == 0 { 0.0 } else { v[i - 1] };
                    let right = if i + 1 == n { 0.0 } else { v[i + 1] };
                    out[i] = 4.0 * v[i] + 0.3 * v[i] * v[i] * v[i]
                        - left
                        - right
                        - ((i as f64) * 0.1).cos();
                }
            },
        )
        .unwrap()
    });

    // 6. Limited-Memory Broyden at n = 5,000.
    let mut lb_ws = roots::LBroydenWorkspace::new(5000, 15);
    let mut lb_x = vec![0.0_f64; 5000];
    let lb_opts = roots::LBroydenOptions::default()
        .with_memory(15)
        .with_tol(1e-10)
        .with_max_iterations(60);

    measure("bs32/lbroyden_5000", 5000, || {
        lb_x.fill(0.0);
        roots::lbroyden_solve_with_workspace(black_box(&mut lb_x), lb_opts, &mut lb_ws, |v, out| {
            let n = v.len();

            for i in 0..n {
                let left = if i == 0 { 0.0 } else { v[i - 1] };
                let right = if i + 1 == n { 0.0 } else { v[i + 1] };
                out[i] = 3.5 * v[i] + 0.2 * v[i].tanh()
                    - 0.5 * left
                    - 0.5 * right
                    - ((i as f64) * 0.017).sin();
            }
        })
        .unwrap()
    });

    // 7. Sparse bordered ContinuationStepper at n = 10,000 (1 step on 1D Bratu PDE).
    if matches_filter("bs32/continuation_sparse_10k_step") {
        let n = 10_000_usize;
        let h = 1.0 / ((n + 1) as f64);
        let h2 = h * h;
        let mut solver = BenchBratuSolver::new(n);
        let u0 = vec![0.0_f64; n];
        let base_stepper = roots::ContinuationStepper::new_with_linear_solver(
            &u0,
            0.0,
            1.0,
            roots::ContinuationOptions::default()
                .with_initial_step(4.0)
                .with_step_bounds(1e-4, 30.0)
                .with_tol(1e-10),
            &mut solver,
        )
        .unwrap();

        measure("bs32/continuation_sparse_10k_step", n, || {
            let mut st = base_stepper.clone();
            st.step_with_linear_solver(
                |u, lam, out| {
                    for i in 0..n {
                        let left = if i == 0 { 0.0 } else { u[i - 1] };
                        let right = if i + 1 == n { 0.0 } else { u[i + 1] };
                        out[i] = (left - 2.0 * u[i] + right) + h2 * lam * u[i].exp();
                    }
                },
                &mut solver,
            )
            .unwrap()
        });
    }
}

fn bs33_benchmarks() {
    use broomstick::compress::{
        CompressWorkspace, ErrorBound, LosslessFloatCodec, LosslessPredictor, ZfpBlockCodec,
    };

    const N: usize = 1_000_000;

    let names = [
        "bs33/zfp_1m_f64_1e6_encode",
        "bs33/zfp_1m_f64_1e6_decode",
        "bs33/zfp_1m_f64_1e9_encode",
        "bs33/zfp_1m_f64_1e9_decode",
        "bs33/lossless_1m_f64_encode",
        "bs33/lossless_1m_f64_decode",
    ];

    if !names.iter().any(|n| matches_filter(n)) {
        return;
    }

    let raw_bytes = (N * 8) as f64;
    let wave: Vec<f64> = (0..N)
        .map(|i| {
            let t = (i as f64) * 0.0005;
            (t).sin() + 0.35 * (2.5 * t).cos() + 0.15 * (-0.01 * t).exp()
        })
        .collect();

    let mut ws = CompressWorkspace::new();
    let mut zfp_buf = vec![0_u8; ZfpBlockCodec::max_compressed_len_f64(N)];
    let mut ll_buf = vec![0_u8; LosslessFloatCodec::max_compressed_len_f64(N)];
    let mut out = vec![0.0_f64; N];

    let w_1e6 =
        simd::compress::zfp_compress_f64_into(ErrorBound::Abs(1e-6), &wave, &mut zfp_buf, &mut ws)
            .unwrap();
    let ratio_1e6 = raw_bytes / (w_1e6 as f64);

    let mut zfp_buf_1e9 = vec![0_u8; ZfpBlockCodec::max_compressed_len_f64(N)];
    let w_1e9 = simd::compress::zfp_compress_f64_into(
        ErrorBound::Abs(1e-9),
        &wave,
        &mut zfp_buf_1e9,
        &mut ws,
    )
    .unwrap();
    let ratio_1e9 = raw_bytes / (w_1e9 as f64);

    let w_ll = simd::compress::lossless_compress_f64_into(
        LosslessPredictor::Auto,
        &wave,
        &mut ll_buf,
        &mut ws,
    )
    .unwrap();
    let ratio_ll = raw_bytes / (w_ll as f64);

    let json_mode = JSON_MODE.with(|m| *m.borrow());

    if !json_mode {
        println!(
            "# BS33 ratios (1M f64 = 8.00 MB): ZFP@1e-6 = {ratio_1e6:.2}x ({w_1e6} B), ZFP@1e-9 = {ratio_1e9:.2}x ({w_1e9} B), Lossless = {ratio_ll:.2}x ({w_ll} B)"
        );
    }

    measure("bs33/zfp_1m_f64_1e6_encode", N, || {
        simd::compress::zfp_compress_f64_into(
            ErrorBound::Abs(1e-6),
            black_box(&wave),
            black_box(&mut zfp_buf),
            &mut ws,
        )
        .unwrap()
    });
    measure("bs33/zfp_1m_f64_1e6_decode", N, || {
        simd::compress::zfp_decompress_f64_into(
            black_box(&zfp_buf[..w_1e6]),
            black_box(&mut out),
            &mut ws,
        )
        .unwrap()
    });
    measure("bs33/zfp_1m_f64_1e9_encode", N, || {
        simd::compress::zfp_compress_f64_into(
            ErrorBound::Abs(1e-9),
            black_box(&wave),
            black_box(&mut zfp_buf_1e9),
            &mut ws,
        )
        .unwrap()
    });
    measure("bs33/zfp_1m_f64_1e9_decode", N, || {
        simd::compress::zfp_decompress_f64_into(
            black_box(&zfp_buf_1e9[..w_1e9]),
            black_box(&mut out),
            &mut ws,
        )
        .unwrap()
    });
    measure("bs33/lossless_1m_f64_encode", N, || {
        simd::compress::lossless_compress_f64_into(
            LosslessPredictor::Auto,
            black_box(&wave),
            black_box(&mut ll_buf),
            &mut ws,
        )
        .unwrap()
    });
    measure("bs33/lossless_1m_f64_decode", N, || {
        simd::compress::lossless_decompress_f64_into(
            black_box(&ll_buf[..w_ll]),
            black_box(&mut out),
            &mut ws,
        )
        .unwrap()
    });
}

fn bs34_benchmarks() {
    use broomstick::stats::{
        DistributionSpec, SparsePce, SparsePceDesign, SparsePceMethod, SparsePceOptions,
        SparseTruncation,
    };

    const D: usize = 50;
    const N_FIT: usize = 220;
    const N_MC: usize = 100_000;

    let names = [
        "bs34/pce_50d_pvt_fit_220_evals",
        "bs34/pce_50d_eval_ws",
        "bs34/pce_50d_grad_ws",
        "bs34/pce_50d_100k_quantiles",
    ];

    if !names.iter().any(|n| matches_filter(n)) {
        return;
    }

    let specs = [DistributionSpec::standard_normal(); D];
    let alpha = 0.35_f64;
    let inv_sqrt2 = core::f64::consts::FRAC_1_SQRT_2;

    let pvt_model = |z: &[f64]| {
        let h2_z0 = (z[0] * z[0] - 1.0) * inv_sqrt2;
        let h2_z2 = (z[2] * z[2] - 1.0) * inv_sqrt2;
        let mut weak = 0.0_f64;

        for (k, &zk) in z.iter().enumerate().take(10).skip(5) {
            weak += 0.002 * ((k - 4) as f64) * zk;
        }

        1.25 + 0.48 * z[0] - 0.35 * z[1]
            + 0.24 * h2_z2
            + 0.18 * z[0] * z[1]
            + 0.14 * z[3] * (alpha * z[4]).cos()
            + 0.09 * h2_z0 * z[2]
            + 0.06 * z[1] * z[2] * z[3]
            + weak
    };

    let opts = SparsePceOptions::default()
        .with_method(SparsePceMethod::AdaptiveLar)
        .with_truncation(SparseTruncation::HyperbolicCross {
            degree: 3,
            q_norm: 1.0,
            max_interaction: Some(2),
        })
        .with_adaptive_enrichment(10, 6, 0.85, Some(3))
        .with_max_active_terms(96)
        .with_patience(24);

    let pce = SparsePce::fit_sparse_model(
        &specs,
        &opts,
        SparsePceDesign::Sobol64 { seed: 2026 },
        N_FIT,
        pvt_model,
    )
    .unwrap();

    // Compute exact analytical Sobol accuracy of the 50D fit for reporting.
    let e_cos = (-0.5 * alpha * alpha).exp();
    let e_cos2 = f64::midpoint(1.0, (-2.0 * alpha * alpha).exp());
    let v_z3_first = 0.14 * 0.14 * e_cos * e_cos;
    let v_z3_z4 = 0.14 * 0.14 * (e_cos2 - e_cos * e_cos);
    let v_weak: f64 = (5..10)
        .map(|k| {
            let w = 0.002 * ((k - 4) as f64);
            w * w
        })
        .sum();
    let exact_var = 0.48_f64.powi(2)
        + 0.35_f64.powi(2)
        + 0.24_f64.powi(2)
        + 0.18_f64.powi(2)
        + 0.14_f64.powi(2) * e_cos2
        + 0.09_f64.powi(2)
        + 0.06_f64.powi(2)
        + v_weak;
    let exact_s1 = [
        0.48_f64.powi(2) / exact_var,
        0.35_f64.powi(2) / exact_var,
        0.24_f64.powi(2) / exact_var,
        v_z3_first / exact_var,
        0.0,
    ];
    let exact_st = [
        (0.48_f64.powi(2) + 0.18_f64.powi(2) + 0.09_f64.powi(2)) / exact_var,
        (0.35_f64.powi(2) + 0.18_f64.powi(2) + 0.06_f64.powi(2)) / exact_var,
        (0.24_f64.powi(2) + 0.09_f64.powi(2) + 0.06_f64.powi(2)) / exact_var,
        (0.14_f64.powi(2) * e_cos2 + 0.06_f64.powi(2)) / exact_var,
        v_z3_z4 / exact_var,
    ];
    let sobol = pce.sobol_indices();
    let mean_err = (pce.mean() - 1.25).abs();
    let var_rel_err = (pce.variance() - exact_var).abs() / exact_var;
    let mut max_sobol_err = 0.0_f64;

    for i in 0..5 {
        max_sobol_err = max_sobol_err
            .max((sobol.first_order[i] - exact_s1[i]).abs())
            .max((sobol.total_order[i] - exact_st[i]).abs());
    }

    assert!(mean_err < 1e-6 && var_rel_err < 1e-6 && max_sobol_err < 1e-6);

    let json_mode = JSON_MODE.with(|m| *m.borrow());

    if !json_mode {
        println!(
            "# BS34 50D PVT SparsePce: evals={N_FIT} (4545x fewer than 1M QMC), terms={}, mean_err={mean_err:.3e}, var_rel_err={var_rel_err:.3e}, max_sobol_err={max_sobol_err:.3e}",
            pce.active_terms()
        );
    }

    measure("bs34/pce_50d_pvt_fit_220_evals", N_FIT, || {
        SparsePce::fit_sparse_model(
            black_box(&specs),
            black_box(&opts),
            SparsePceDesign::Sobol64 { seed: 2026 },
            N_FIT,
            pvt_model,
        )
        .unwrap()
    });

    let mut ws = pce.new_workspace();
    let mut query = [0.0_f64; D];
    query[0] = 0.7;
    query[1] = -0.4;
    query[2] = 0.9;
    query[3] = -0.6;
    query[4] = 0.3;
    let mut grad = [0.0_f64; D];

    measure("bs34/pce_50d_eval_ws", 1024, || {
        let mut acc = 0.0_f64;

        for _ in 0..1024 {
            acc += pce.eval_with_workspace(black_box(&query), &mut ws).unwrap();
        }

        acc
    });

    measure("bs34/pce_50d_grad_ws", 1024, || {
        for _ in 0..1024 {
            pce.gradient_with_workspace(black_box(&query), black_box(&mut grad), &mut ws)
                .unwrap();
        }

        grad[0]
    });

    let probs = [0.01, 0.05, 0.50, 0.95, 0.99];
    let mut quantiles = [0.0_f64; 5];
    let mut sample_buf = vec![0.0_f64; N_MC];

    measure("bs34/pce_50d_100k_quantiles", N_MC, || {
        pce.surrogate_quantiles_with_workspace(
            black_box(&probs),
            black_box(&mut quantiles),
            0xB534_CAFE,
            black_box(&mut sample_buf),
            &mut ws,
        )
        .unwrap();
        quantiles
    });
}

fn main() {
    let json_mode = std::env::args().any(|a| a == "--json");
    JSON_MODE.with(|m| *m.borrow_mut() = json_mode);

    if !json_mode {
        println!(
            "{}-{} | {SAMPLES} samples | {LEN} items per batch",
            std::env::consts::ARCH,
            std::env::consts::OS
        );
        println!("{:<32} {:>12} {:>12}", "Benchmark", "ns/call", "ns/item");
    }

    complex();
    views();
    slices();
    odd_tails();
    streaming_dram();
    qmc_and_gek();
    ehvi();
    polynomials_and_ad();
    interpolation();
    intervals();
    quadrature();
    searches();
    bs32_benchmarks();
    bs33_benchmarks();
    bs34_benchmarks();
    if json_mode {
        let git_sha = std::process::Command::new("git")
            .args(["rev-parse", "--short", "HEAD"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
            .unwrap_or_else(|| "unknown".to_owned());
        let host_profile = format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS);

        println!("{{");
        println!("  \"git_sha\": \"{git_sha}\",");
        println!("  \"host_profile\": \"{host_profile}\",");
        println!("  \"cpu_arch\": \"{}\",", std::env::consts::ARCH);
        println!("  \"gpu_arch\": \"none\",");
        println!("  \"samples\": {SAMPLES},");
        println!("  \"batch_len\": {LEN},");
        println!("  \"benchmarks\": {{");

        RECORDS.with(|r| {
            let recs = r.borrow();

            for (idx, (name, ns_call, ns_item)) in recs.iter().enumerate() {
                let comma = if idx + 1 < recs.len() { "," } else { "" };
                println!(
                    "    \"{name}\": {{ \"ns_per_call\": {ns_call:.3}, \"ns_per_item\": {ns_item:.4} }}{comma}"
                );
            }
        });

        println!("  }}");
        println!("}}");
    }
}

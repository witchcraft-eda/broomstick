//! Counting-allocator verification ensuring zero heap allocations (`alloc_count == 0`)
//! across all post-init `broomstick` Tier-1 hot loops (`simd::elem`, `dot2`, `Sobol`, `OwenSobol`,
//! `GaussianProcess`, `GradientEnhancedGp`, `Ehvi2dCache`, `Ehvi3dCache`, `QnehviWorkspace`,
//! `NutsWorkspace`, `MultiTaylorModel`, `ReverseTape`, `core`, `roots`, `quadrature`, `interval`,
//! and `complex`).

#![cfg(all(feature = "full", feature = "std"))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use broomstick::core::compensated::DoubleDouble;
use broomstick::core::special::complex::{ComplexF64, bessel_j, cgamma, faddeeva};
use broomstick::core::{math, poly, smooth, special};
use broomstick::differentiation::{
    Dual, HyperDual, Jet, ReverseTape, TapeNode, Taylor, gradient, hessian_forward,
};
use broomstick::interpolation::{
    Axis, BicubicGrid, Boundary, Cursor, Curve, GaussianProcess, GpKernel, GradientEnhancedGp,
    Interpolation, MonotoneBicubicGrid,
};
use broomstick::interval::{Interval, MultiTaylorModel};
use broomstick::quadrature::{clenshaw_curtis, gauss_legendre_15, gauss_legendre_31};
use broomstick::stats::acquisition::{Ehvi2dCache, Ehvi3dCache, QnehviWorkspace};
use broomstick::stats::mcmc::{NutsWorkspace, nuts_step_with_workspace};
use broomstick::stats::qmc::{Halton, OwenSobol, OwenSobolFixed, Sobol, SobolFixed};
use broomstick::stats::{
    Beta, ContinuousDistribution, Gamma, Normal, ObjectiveSense, P2Quantile, StudentT,
    expected_improvement, log_expected_improvement, ucb,
};
use broomstick::sum::{
    BlockedNeumaier, ExactSum, Neumaier, OnlineCovariance, OnlineStats, SumAlgorithm, WideNeumaier,
    adaptive_dot, dot2, scaled_dot_with_norms,
};
use broomstick::{Complex64, interval, roots, simd};

struct ThreadLocalCountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

#[inline]
fn record_alloc() {
    let _ = TRACKING.try_with(|tracking| {
        if tracking.get() {
            let _ = ALLOC_COUNT.try_with(|count| count.set(count.get() + 1));
        }
    });
}

// SAFETY: Delegates every allocation, deallocation, and reallocation directly to `std::alloc::System`
// while incrementing thread-local counters without allocating.
unsafe impl GlobalAlloc for ThreadLocalCountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY: Caller guarantees `layout` meets `GlobalAlloc::alloc` preconditions.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY: Caller guarantees `layout` meets `GlobalAlloc::alloc_zeroed` preconditions.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        // SAFETY: Caller guarantees `ptr`, `layout`, and `new_size` meet `GlobalAlloc::realloc` preconditions.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Caller guarantees `ptr` and `layout` match a live allocation from `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: ThreadLocalCountingAlloc = ThreadLocalCountingAlloc;

struct TrackingGuard;

impl Drop for TrackingGuard {
    fn drop(&mut self) {
        TRACKING.with(|t| t.set(false));
    }
}

/// Execute `f` while counting every heap allocation (`alloc`, `alloc_zeroed`, `realloc`)
/// on the current thread, returning `(result, alloc_count)`.
fn count_allocs<R>(f: impl FnOnce() -> R) -> (R, usize) {
    // Touch both TLS slots before enabling tracking so no lazy TLS setup is ever charged.
    ALLOC_COUNT.with(|c| c.set(0));
    TRACKING.with(|t| t.set(true));
    let guard = TrackingGuard;
    let result = f();
    let count = ALLOC_COUNT.with(Cell::get);
    drop(guard);
    (result, count)
}

fn assert_zero_allocs<R>(label: &str, f: impl FnOnce() -> R) -> R {
    let (result, count) = count_allocs(f);
    assert_eq!(
        count, 0,
        "hot path `{label}` performed {count} unexpected heap allocation(s)"
    );
    result
}

#[test]
fn counting_allocator_detects_real_heap_allocations() {
    let (v, count) = count_allocs(|| {
        let mut buf = Vec::with_capacity(64);
        buf.push(1.0_f64);
        black_box(buf)
    });
    assert_eq!(v.len(), 1);
    assert!(count >= 1, "counting allocator failed to observe Vec alloc");
}

#[test]
fn broomstick_hot_loops_perform_zero_heap_allocations() {
    const N: usize = 512;
    const DIM: usize = 8;
    const N_GEK: usize = 40; // m = 40 * 9 = 360 > 320 to verify GpWorkspace zero-alloc!

    let xs: Vec<f64> = (0..N).map(|i| (i as f64 * 0.013).sin()).collect();
    let ys: Vec<f64> = (0..N).map(|i| (i as f64 * 0.019).cos()).collect();
    let pos: Vec<f64> = (0..N).map(|i| 0.2 + (i as f64) * 0.05).collect();
    let xs32: Vec<f32> = xs.iter().map(|&v| v as f32).collect();
    let ys32: Vec<f32> = ys.iter().map(|&v| v as f32).collect();
    let pos32: Vec<f32> = pos.iter().map(|&v| v as f32).collect();

    let mut out = vec![0.0_f64; N];
    let mut cos_out = vec![0.0_f64; N];
    let mut out32 = vec![0.0_f32; N];
    let mut cos_out32 = vec![0.0_f32; N];

    assert_zero_allocs("simd::elem f64", || {
        simd::elem::exp_into(&xs, &mut out).unwrap();
        simd::elem::expm1_into(&xs, &mut out).unwrap();
        simd::elem::ln_into(&pos, &mut out).unwrap();
        simd::elem::ln_1p_into(&pos, &mut out).unwrap();
        simd::elem::sin_cos_into(&xs, &mut out, &mut cos_out).unwrap();
        simd::elem::tanh_into(&xs, &mut out).unwrap();
        simd::elem::sqrt_into(&pos, &mut out).unwrap();
        simd::elem::recip_sqrt_into(&pos, &mut out).unwrap();
        simd::elem::limexp_into(&pos, &mut out, 40.0).unwrap();
        simd::elem::softplus_into(&xs, &mut out).unwrap();
    });

    assert_zero_allocs("simd::elem f32", || {
        simd::elem::exp_into(&xs32, &mut out32).unwrap();
        simd::elem::expm1_into(&xs32, &mut out32).unwrap();
        simd::elem::ln_into(&pos32, &mut out32).unwrap();
        simd::elem::ln_1p_into(&pos32, &mut out32).unwrap();
        simd::elem::sin_cos_into(&xs32, &mut out32, &mut cos_out32).unwrap();
        simd::elem::tanh_into(&xs32, &mut out32).unwrap();
        simd::elem::sqrt_into(&pos32, &mut out32).unwrap();
        simd::elem::recip_sqrt_into(&pos32, &mut out32).unwrap();
        simd::elem::limexp_into(&pos32, &mut out32, 40.0).unwrap();
        simd::elem::softplus_into(&xs32, &mut out32).unwrap();
    });

    assert_zero_allocs("sum::dot2 + simd reductions", || {
        let _ = dot2(&xs, &ys).unwrap();
        let _ = dot2(&xs32, &ys32).unwrap();
        let _ = Neumaier::sum(xs.iter().copied());
        let _ = simd::sum_blocked_neumaier(&xs);
        let _ = simd::dot_blocked_neumaier(&xs, &ys).unwrap();
        let _ = simd::norm_l2(&xs);
        let _ = simd::min_max(&xs);
    });

    let mut sobol = Sobol::new(32).unwrap();
    let mut sobol_scr = Sobol::with_scramble(32, 42).unwrap();
    let mut sobol_fixed = SobolFixed::<16>::new().unwrap();
    let mut owen = OwenSobol::new(32, 99).unwrap();
    let mut owen_fixed = OwenSobolFixed::<16>::new(123).unwrap();
    let mut pt32 = [0.0_f64; 32];

    assert_zero_allocs("qmc::sobol + owen_sobol", || {
        for _ in 0..64 {
            sobol.next_into(&mut pt32).unwrap();
            sobol_scr.next_into(&mut pt32).unwrap();
            let _ = sobol_fixed.next_point();
            owen.next_into(&mut pt32).unwrap();
            let _ = owen_fixed.next_point();
        }
    });

    // GP and GEK predictions (both stack fast path and large workspace path).
    let mut q_gen = Sobol::new(DIM).unwrap();
    let mut pts_owned = Vec::with_capacity(N_GEK);
    let mut vals = Vec::with_capacity(N_GEK);
    let mut grads_owned = Vec::with_capacity(N_GEK);

    for _ in 0..N_GEK {
        let mut p = vec![0.0_f64; DIM];
        q_gen.next_into(&mut p).unwrap();
        let v: f64 = p
            .iter()
            .enumerate()
            .map(|(i, &x)| ((i + 1) as f64 * x).sin())
            .sum();
        let g: Vec<f64> = p
            .iter()
            .enumerate()
            .map(|(i, &x)| ((i + 1) as f64) * ((i + 1) as f64 * x).cos())
            .collect();
        pts_owned.push(p);
        vals.push(v);
        grads_owned.push(g);
    }

    let pts_refs: Vec<&[f64]> = pts_owned.iter().map(Vec::as_slice).collect();
    let grads_refs: Vec<&[f64]> = grads_owned.iter().map(Vec::as_slice).collect();
    let kernel = GpKernel::ArdMatern52 {
        length_scales: vec![0.5, 0.6, 0.7, 0.8, 0.55, 0.65, 0.75, 0.85],
        variance: 1.1,
    };

    let gp = GaussianProcess::fit(&pts_refs, &vals, kernel.clone(), 1e-6).unwrap();
    let gek = GradientEnhancedGp::fit(&pts_refs, &vals, &grads_refs, kernel, 1e-6, 1e-6).unwrap();
    let mut gp_ws = gp.new_workspace();
    let mut gek_ws = gek.new_workspace();
    let query = [0.23_f64, 0.41, 0.67, 0.12, 0.88, 0.54, 0.35, 0.79];

    assert_zero_allocs("GaussianProcess predict_mean + predict + workspace", || {
        for _ in 0..32 {
            let _ = gp.predict_mean(&query).unwrap();
            let _ = gp.predict(&query).unwrap();
            let _ = gp.predict_with_workspace(&query, &mut gp_ws).unwrap();
        }
    });

    assert_zero_allocs(
        "GradientEnhancedGp predict_mean + workspace (m=360)",
        || {
            for _ in 0..32 {
                let _ = gek.predict_mean(&query).unwrap();
                let _ = gek.predict_with_workspace(&query, &mut gek_ws).unwrap();
            }
        },
    );

    // BS25b: Ehvi2dCache, Ehvi3dCache, and box-clipped QnehviWorkspace.
    let front_2d: Vec<[f64; 2]> = (0..32)
        .map(|i| {
            let t = (i as f64 + 0.5) / 32.0;
            [0.2 + 1.8 * t, 0.2 + 1.8 * (1.0 - t).sqrt()]
        })
        .collect();
    let front_3d: Vec<[f64; 3]> = (0..40)
        .map(|i| {
            let a = (i as f64 + 0.5) / 40.0;
            let b = ((i * 7 % 40) as f64 + 0.5) / 40.0;
            let x = 0.2 + 1.6 * a;
            let y = 0.2 + 1.6 * b;
            let z = 0.2 + 1.6 * (2.0 - a - b).max(0.05);
            [x, y, z]
        })
        .collect();

    let ehvi2 = Ehvi2dCache::new(
        &front_2d,
        [3.0, 3.0],
        [ObjectiveSense::Minimize, ObjectiveSense::Minimize],
    )
    .unwrap();
    let ehvi3 = Ehvi3dCache::new(
        &front_3d,
        [3.0, 3.0, 3.0],
        [
            ObjectiveSense::Minimize,
            ObjectiveSense::Minimize,
            ObjectiveSense::Minimize,
        ],
    )
    .unwrap();
    let mut qnehvi_ws_2d = QnehviWorkspace::new(2, 4, 32, 0x1234_5678).unwrap();
    let mut qnehvi_ws_3d = QnehviWorkspace::new(3, 4, 32, 0x8765_4321).unwrap();

    let means_2d = [[0.7, 0.8], [0.9, 0.6], [0.5, 1.1], [1.2, 0.5]];
    let stds_2d = [[0.2, 0.25], [0.15, 0.2], [0.3, 0.15], [0.18, 0.22]];
    let means_3d = [
        [0.6, 0.7, 0.8],
        [0.9, 0.5, 0.9],
        [0.5, 1.0, 0.6],
        [0.8, 0.8, 0.5],
    ];
    let stds_3d = [
        [0.2, 0.25, 0.2],
        [0.15, 0.2, 0.25],
        [0.22, 0.18, 0.2],
        [0.2, 0.2, 0.18],
    ];

    assert_zero_allocs(
        "Ehvi2dCache + Ehvi3dCache evaluate/grad/qnehvi_with_workspace",
        || {
            for _ in 0..16 {
                let _ = ehvi2.evaluate([0.75, 0.85], [0.2, 0.25]).unwrap();
                let _ = ehvi2
                    .evaluate_with_gradient([0.75, 0.85], [0.2, 0.25])
                    .unwrap();
                let _ = ehvi2
                    .qnehvi_with_workspace(&means_2d, &stds_2d, &mut qnehvi_ws_2d)
                    .unwrap();

                let _ = ehvi3.evaluate([0.75, 0.85, 0.9], [0.2, 0.25, 0.2]).unwrap();
                let _ = ehvi3
                    .evaluate_with_gradient([0.75, 0.85, 0.9], [0.2, 0.25, 0.2])
                    .unwrap();
                let _ = ehvi3
                    .qnehvi_with_workspace(&means_3d, &stds_3d, &mut qnehvi_ws_3d)
                    .unwrap();
            }
        },
    );

    // BS25b: Warm NUTS draws via flat iterative NutsWorkspace.
    let mut nuts_ws = NutsWorkspace::new(4, 6, 0xCAFE_BABE_1234).unwrap();
    let mut q_nuts = [0.4_f64, -0.3, 0.2, -0.5];
    let mut grad_nuts = [0.0_f64; 4];
    let target_log_prob = |q: &[f64], g: &mut [f64]| -> f64 {
        let mut lp = 0.0;

        for i in 0..q.len() {
            let scale = 1.0 + 0.5 * (i as f64);
            lp -= 0.5 * scale * q[i] * q[i];
            g[i] = -scale * q[i];
        }

        lp
    };
    let mut lp_nuts = target_log_prob(&q_nuts, &mut grad_nuts);

    assert_zero_allocs("NUTS warm draws via NutsWorkspace", || {
        for _ in 0..32 {
            let info = nuts_step_with_workspace(
                &mut q_nuts,
                &mut grad_nuts,
                lp_nuts,
                0.35,
                1_000.0,
                &mut nuts_ws,
                target_log_prob,
            )
            .unwrap();
            lp_nuts = info.log_prob;
        }
    });

    // BS25b: MultiTaylorModel zero-alloc hot ops & zero metadata allocations.
    let dom = [
        Interval::from_bounds(-1.0_f64, 1.5).unwrap(),
        Interval::from_bounds(0.25, 2.0).unwrap(),
        Interval::from_bounds(-0.5, 0.75).unwrap(),
        Interval::from_bounds(0.1, 0.9).unwrap(),
    ];
    let [tx, ty, tz, tw] = MultiTaylorModel::<f64, 4, 4>::variables(dom).unwrap();
    let tm_a =
        (&(&tx * &ty) + &(&tz * &tw)).add_remainder(Interval::from_bounds(-1e-6, 1e-6).unwrap());
    let tm_b =
        (&(&tx - &tz) * &(&ty + &tw)).add_remainder(Interval::from_bounds(-2e-6, 3e-6).unwrap());
    let mut tm_out = MultiTaylorModel::<f64, 4, 4>::constant(0.0).unwrap();
    let tm_factor = Interval::from_bounds(0.75, 1.25).unwrap();

    assert_zero_allocs(
        "MultiTaylorModel poly_enclosure + eval_point + *_into",
        || {
            for _ in 0..16 {
                let _ = tm_a.poly_enclosure();
                let _ = tm_a.enclosure();
                let _ = tm_a.eval_point([0.2, -0.3, 0.5, -0.1]).unwrap();
                tm_a.add_into(&tm_b, &mut tm_out);
                tm_a.sub_into(&tm_b, &mut tm_out);
                tm_a.mul_into(&tm_b, &mut tm_out);
                tm_a.scale_into(tm_factor, &mut tm_out);
                tm_a.neg_into(&mut tm_out);
            }
        },
    );

    // BS25b: ReverseTape zero-alloc scratch evaluation & backward sweep.
    assert_eq!(std::mem::size_of::<TapeNode<f64>>(), 24);
    let mut nodes = [TapeNode::<f64>::empty(); 64];
    let mut adjoints = [0.0_f64; 64];

    assert_zero_allocs("ReverseTape from_scratch forward + backward_into", || {
        for k in 0..32 {
            let tape = ReverseTape::from_scratch(&mut nodes);
            let x0 = tape.var(0.5 + 0.01 * (k as f64));
            let x1 = tape.var(1.2 - 0.01 * (k as f64));
            let shifted = (x0 + 3.0) * (x1 - 0.25);
            let out = shifted.exp_m1() + x0.powi(3);
            tape.backward_into(out, &mut adjoints).unwrap();
        }
    });
}

#[test]
fn zero_alloc_simd_elem_all_kernels_f64_and_f32() {
    // Mix normal, edge, subnormal, negative-zero, and non-multiple-of-32/64 lengths.
    let len = 131;
    let signed64: Vec<f64> = (0..len)
        .map(|i| match i {
            3 => -0.0,
            19 => 1e7,
            47 => -800.0,
            91 => f64::NAN,
            113 => f64::INFINITY,
            _ => (i as f64 - 64.0) * 0.37,
        })
        .collect();
    let pos64: Vec<f64> = (0..len)
        .map(|i| match i {
            5 => f64::from_bits(1),
            37 => 0.0,
            73 => -1.0,
            _ => 0.1 + (i as f64) * 0.55,
        })
        .collect();
    let signed32: Vec<f32> = signed64.iter().map(|&x| x as f32).collect();
    let pos32: Vec<f32> = pos64.iter().map(|&x| x as f32).collect();

    let mut out64 = vec![0.0_f64; len];
    let mut cos64 = vec![0.0_f64; len];
    let mut out32 = vec![0.0_f32; len];
    let mut cos32 = vec![0.0_f32; len];

    assert_zero_allocs("simd::elem f64 (all 10 kernels, edges + odd tail)", || {
        simd::elem::exp_into(black_box(&signed64), black_box(&mut out64)).unwrap();
        simd::elem::expm1_into(black_box(&signed64), black_box(&mut out64)).unwrap();
        simd::elem::ln_into(black_box(&pos64), black_box(&mut out64)).unwrap();
        simd::elem::ln_1p_into(black_box(&pos64), black_box(&mut out64)).unwrap();
        simd::elem::sin_cos_into(
            black_box(&signed64),
            black_box(&mut out64),
            black_box(&mut cos64),
        )
        .unwrap();
        simd::elem::tanh_into(black_box(&signed64), black_box(&mut out64)).unwrap();
        simd::elem::sqrt_into(black_box(&pos64), black_box(&mut out64)).unwrap();
        simd::elem::recip_sqrt_into(black_box(&pos64), black_box(&mut out64)).unwrap();
        simd::elem::limexp_into(black_box(&pos64), black_box(&mut out64), 40.0).unwrap();
        simd::elem::softplus_into(black_box(&signed64), black_box(&mut out64)).unwrap();
    });

    assert_zero_allocs("simd::elem f32 (all 10 kernels, edges + odd tail)", || {
        simd::elem::exp_into(black_box(&signed32), black_box(&mut out32)).unwrap();
        simd::elem::expm1_into(black_box(&signed32), black_box(&mut out32)).unwrap();
        simd::elem::ln_into(black_box(&pos32), black_box(&mut out32)).unwrap();
        simd::elem::ln_1p_into(black_box(&pos32), black_box(&mut out32)).unwrap();
        simd::elem::sin_cos_into(
            black_box(&signed32),
            black_box(&mut out32),
            black_box(&mut cos32),
        )
        .unwrap();
        simd::elem::tanh_into(black_box(&signed32), black_box(&mut out32)).unwrap();
        simd::elem::sqrt_into(black_box(&pos32), black_box(&mut out32)).unwrap();
        simd::elem::recip_sqrt_into(black_box(&pos32), black_box(&mut out32)).unwrap();
        simd::elem::limexp_into(black_box(&pos32), black_box(&mut out32), 40.0).unwrap();
        simd::elem::softplus_into(black_box(&signed32), black_box(&mut out32)).unwrap();
    });
}

#[test]
fn zero_alloc_simd_transforms_scans_and_reductions() {
    let len = 517;
    let a64: Vec<f64> = (0..len).map(|i| (i as f64 * 0.03).sin()).collect();
    let b64: Vec<f64> = (0..len).map(|i| (i as f64 * 0.05).cos()).collect();
    let c64: Vec<f64> = (0..len).map(|i| (i as f64) * 1e-3).collect();
    let mut out64 = vec![0.0_f64; len];

    let a32: Vec<f32> = a64.iter().map(|&x| x as f32).collect();
    let b32: Vec<f32> = b64.iter().map(|&x| x as f32).collect();
    let c32: Vec<f32> = c64.iter().map(|&x| x as f32).collect();
    let mut out32 = vec![0.0_f32; len];

    assert_zero_allocs("simd transforms, scans & reductions (f64 + f32)", || {
        simd::scale_into(&a64, &mut out64, 1.8).unwrap();
        simd::divide_into(&a64, &mut out64, 2.5).unwrap();
        simd::affine_into(&a64, &mut out64, 1.8, 32.0).unwrap();
        simd::inverse_affine_into(&a64, &mut out64, 1.8, 32.0).unwrap();
        simd::axpy_into(1.5, &a64, &mut out64).unwrap();
        simd::axpby_into(1.5, &a64, -0.5, &b64, &mut out64).unwrap();
        simd::fma_into(&a64, &b64, &c64, &mut out64).unwrap();
        simd::abs_into(&a64, &mut out64).unwrap();
        simd::clamp_into(&a64, &mut out64, -0.5, 0.5).unwrap();
        simd::prefix_sum_into(&a64, &mut out64).unwrap();
        black_box(simd::all_finite(&a64));
        black_box(simd::min_max(&a64));
        black_box(simd::max_abs(&a64));
        black_box(simd::sum_blocked_neumaier(&a64));
        black_box(simd::sum_abs(&a64));
        black_box(simd::dot_blocked_neumaier(&a64, &b64).unwrap());
        black_box(simd::norm_l2(&a64));

        simd::scale_into(&a32, &mut out32, 1.8).unwrap();
        simd::affine_into(&a32, &mut out32, 1.8, 32.0).unwrap();
        simd::axpy_into(1.5_f32, &a32, &mut out32).unwrap();
        simd::axpby_into(1.5_f32, &a32, -0.5_f32, &b32, &mut out32).unwrap();
        simd::fma_into(&a32, &b32, &c32, &mut out32).unwrap();
        simd::abs_into(&a32, &mut out32).unwrap();
        simd::clamp_into(&a32, &mut out32, -0.5_f32, 0.5_f32).unwrap();
        simd::prefix_sum_into(&a32, &mut out32).unwrap();
        black_box(simd::all_finite(&a32));
        black_box(simd::min_max(&a32));
        black_box(simd::max_abs(&a32));
        black_box(simd::sum_blocked_neumaier(&a32));
        black_box(simd::sum_abs(&a32));
        black_box(simd::dot_blocked_neumaier(&a32, &b32).unwrap());
        black_box(simd::norm_l2(&a32));
    });
}

#[test]
fn zero_alloc_sum_dot2_and_online_stats() {
    let a64: Vec<f64> = (0..1024).map(|i| (i as f64 * 0.01).sin()).collect();
    let b64: Vec<f64> = (0..1024).map(|i| (i as f64 * 0.02).cos()).collect();
    let a32: Vec<f32> = a64.iter().map(|&x| x as f32).collect();
    let b32: Vec<f32> = b64.iter().map(|&x| x as f32).collect();

    assert_zero_allocs("sum reductions, dot2 & online stats", || {
        black_box(dot2(&a64, &b64).unwrap());
        black_box(dot2(&a32, &b32).unwrap());
        black_box(adaptive_dot(&a64, &b64).unwrap());
        black_box(scaled_dot_with_norms(&a64, &b64).unwrap());
        black_box(Neumaier::sum(a64.iter().copied()));
        black_box(WideNeumaier::sum(a32.iter().copied()));
        black_box(BlockedNeumaier::sum(a64.iter().copied()));
        black_box(ExactSum::sum(a64.iter().copied()));

        let stats: OnlineStats<f64> = a64.iter().copied().collect();
        black_box(stats);

        let mut cov = OnlineCovariance::<f64>::new();
        for (&x, &y) in a64.iter().zip(&b64) {
            cov.push(x, y);
        }
        black_box(cov);
    });
}

#[test]
fn zero_alloc_stats_qmc_distributions_and_acquisitions() {
    // Initialize runtime-dimensional QMC generators once outside the hot loop.
    let mut sobol = Sobol::with_scramble(8, 0x1234_5678).unwrap();
    let mut owen = OwenSobol::new(8, 0xCAFE_BABE).unwrap();
    let mut halton = Halton::new(8).unwrap();
    let mut pt = [0.0_f64; 8];

    let normal = Normal::new(0.0, 1.0).unwrap();
    let student_t = StudentT::new(5.0).unwrap();
    let gamma = Gamma::new(2.5, 1.5).unwrap();
    let beta = Beta::new(2.0, 3.0).unwrap();

    assert_zero_allocs("stats QMC streams, distributions & acquisitions", || {
        let mut sobol_fixed = SobolFixed::<4>::with_scramble(42).unwrap();
        let mut owen_fixed = OwenSobolFixed::<4>::new(42).unwrap();
        let mut p2 = P2Quantile::new(0.95).unwrap();

        for _ in 0..256 {
            sobol.next_into(&mut pt).unwrap();
            black_box(&pt);
            owen.next_into(&mut pt).unwrap();
            black_box(&pt);
            halton.next_into(&mut pt).unwrap();
            black_box(&pt);
            black_box(sobol_fixed.next_point());
            black_box(owen_fixed.next_point());
            p2.update(pt[0]);
        }
        black_box(p2.estimate());

        for &u in &[0.05_f64, 0.25, 0.5, 0.75, 0.95] {
            let x = normal.quantile(u).unwrap();
            black_box(normal.pdf(x));
            black_box(normal.cdf(x));
            black_box(student_t.cdf(x));
            black_box(gamma.cdf(u + 0.5));
            black_box(beta.cdf(u));
        }

        black_box(expected_improvement(1.2, 0.4, 1.0, 0.01, ObjectiveSense::Minimize).unwrap());
        black_box(log_expected_improvement(1.2, 0.4, 1.0, 0.01, ObjectiveSense::Minimize).unwrap());
        black_box(ucb(1.2, 0.4, 2.0, ObjectiveSense::Minimize).unwrap());
    });
}

#[test]
fn zero_alloc_interpolation_warm_queries_and_gp() {
    let knots: Vec<f64> = (0..128).map(|i| i as f64).collect();
    let samples: Vec<f64> = knots.iter().map(|x| (x * 0.1).sin()).collect();
    let curve = Curve::new(
        Axis::new(knots, Boundary::Clamp),
        samples,
        Interpolation::MonotoneCubic,
    )
    .unwrap();

    let xs: Vec<f64> = (0..16).map(|i| i as f64).collect();
    let ys: Vec<f64> = (0..16).map(|i| i as f64).collect();
    let mut vals = Vec::with_capacity(256);
    for &x in &xs {
        for &y in &ys {
            vals.push((x * 0.2).sin() * (y * 0.2).cos());
        }
    }
    let bicubic = BicubicGrid::new(
        [
            Axis::new(xs.clone(), Boundary::Clamp),
            Axis::new(ys.clone(), Boundary::Clamp),
        ],
        vals.clone(),
    )
    .unwrap();
    let mono_grid = MonotoneBicubicGrid::new(
        [
            Axis::new(xs, Boundary::Clamp),
            Axis::new(ys, Boundary::Clamp),
        ],
        vals,
        false,
    )
    .unwrap();

    let sites = [
        [0.0_f64, 0.0, 0.0],
        [1.0, 0.2, -0.5],
        [-0.4, 0.9, 0.3],
        [0.5, -0.7, 0.8],
        [-0.8, -0.3, -0.6],
        [0.3, 0.4, -0.2],
    ];
    let site_refs: Vec<&[f64]> = sites.iter().map(|s| s.as_slice()).collect();
    let targets: Vec<f64> = sites
        .iter()
        .map(|s| s[0].sin() + s[1].cos() + 0.5 * s[2])
        .collect();
    let gp = GaussianProcess::fit(
        &site_refs,
        &targets,
        GpKernel::Matern52 {
            length_scale: 1.0,
            variance: 1.0,
        },
        1e-8,
    )
    .unwrap();

    assert_zero_allocs("interpolation Curve / Grids / GP predict", || {
        let mut cursor = Cursor::default();
        for i in 0..100 {
            let x = 10.0 + (i as f64) * 0.25;
            black_box(curve.sample(x).unwrap());
            black_box(curve.sample_with_cursor(x, &mut cursor).unwrap());
            black_box(curve.sample_with_slope_and_cursor(x, &mut cursor).unwrap());
        }

        for i in 0..32 {
            let p = [1.5 + (i as f64) * 0.3, 2.2 + (i as f64) * 0.2];
            black_box(bicubic.sample(p).unwrap());
            black_box(bicubic.sample_with_gradient(p).unwrap());
            black_box(mono_grid.sample(p).unwrap());
            black_box(mono_grid.sample_with_gradient(p).unwrap());
        }

        for i in 0..64 {
            let q = [-0.5 + (i as f64) * 0.02, 0.1, -0.2 + (i as f64) * 0.01];
            black_box(gp.predict_mean(&q).unwrap());
            black_box(gp.predict(&q).unwrap());
        }
    });
}

#[test]
fn zero_alloc_differentiation_forward_and_warm_reverse_tape() {
    // Pre-allocate an owned tape and adjoint buffer once, then warm-reuse via `reset()`.
    let owned_tape = ReverseTape::<f64>::with_capacity(64);
    let mut adj_vec = vec![0.0_f64; 64];

    assert_zero_allocs(
        "differentiation Dual / Jet / HyperDual / Taylor / ReverseTape",
        || {
            let x = Dual::variable(black_box(1.25_f64));
            black_box((x.sin().exp() / (x * x + 1.0).sqrt()).into_parts());

            black_box(gradient(
                |[a, b, c, d]: [Jet<f64, 4>; 4]| (a * b + c).sin() + (d * d + 1.0).ln(),
                [1.1, -0.5, 0.7, 2.3],
            ));
            black_box(hessian_forward(
                |[a, b, c]: [HyperDual<f64>; 3]| {
                    (a * b).exp() * c.sin() + (a * a + c * c + 1.0).ln()
                },
                [1.1, -0.5, 0.7],
            ));

            let t = Taylor::<f64, 5>::variable(0.75);
            black_box((t.sin() * t.exp()).derivatives());

            // 1. Pure stack-scratch ReverseTape (no heap at all).
            let mut nodes = [TapeNode::empty(); 64];
            let mut adj_stack = [0.0_f64; 64];
            let scratch_tape = ReverseTape::from_scratch(&mut nodes);
            for k in 0..16 {
                scratch_tape.reset();
                let a = scratch_tape.var(1.0 + (k as f64) * 0.05);
                let b = scratch_tape.var(-0.4);
                let y = (a * b).exp() + (a * a + b * b).sqrt().ln();
                scratch_tape.backward_into(y, &mut adj_stack).unwrap();
                black_box(adj_stack[0]);
            }

            // 2. Warm heap-backed ReverseTape reused across iterations via `reset()`.
            let mut grad = [0.0_f64; 3];
            for k in 0..16 {
                owned_tape.reset();
                let a = owned_tape.var(0.5 + (k as f64) * 0.02);
                let b = owned_tape.var(1.2);
                let c = owned_tape.var(-0.3);
                let y = (a * b + c).sin() + (a * a + c * c + 1.0).ln();
                owned_tape
                    .gradient_into(&[a, b, c], y, &mut adj_vec, &mut grad)
                    .unwrap();
                black_box(grad);
            }
        },
    );
}

#[test]
fn zero_alloc_core_roots_quadrature_interval_and_complex() {
    let a = Interval::<f64>::from_bounds(-1.25, 2.5).unwrap();
    let b = Interval::<f64>::from_bounds(0.5, 1.5).unwrap();
    let lhs = vec![a; 128];
    let rhs = vec![b; 128];
    let mut out = vec![Interval::empty(); 128];

    assert_zero_allocs(
        "core math/special/smooth, roots, fixed quad, interval & complex",
        || {
            // Core deterministic cross-ISA math & special functions
            for i in 1..32 {
                let x = (i as f64) * 0.25;
                black_box(math::exp(x));
                black_box(math::expm1(x));
                black_box(math::ln(x));
                black_box(math::ln_1p(x));
                black_box(math::sin_cos(x));
                black_box(math::tanh(x));
                black_box(math::pow(x, 1.3));
                black_box(math::atan2(x, 1.5));
                black_box(special::erf(x));
                black_box(special::erfc(x));
                black_box(special::erfcx(x));
                black_box(special::lgamma(x));
                black_box(special::j0(x));
                black_box(special::normal_cdf(x));
                black_box(special::normal_inv_cdf(0.5));
                black_box(faddeeva(ComplexF64::new(x, 0.5)));
                black_box(cgamma(ComplexF64::new(x, 0.5)));
                black_box(bessel_j(0.5, ComplexF64::new(x, 0.25)));
                black_box(smooth::smooth_max(x, 1.0, 0.1));
                black_box(smooth::smooth_exp_lim(x * 10.0, 40.0));
                let _ = black_box(DoubleDouble::from(x).exp());
            }
            let _ = black_box(poly::cubic_roots(1.0_f64, -6.0, 11.0, -6.0));

            // Roots
            let f = |x: f64| x * x - 2.0;
            let _ = black_box(roots::brent(1.0, 2.0, f).unwrap());
            let _ = black_box(roots::toms748(1.0, 2.0, f).unwrap());
            let _ = black_box(roots::bisect(1.0, 2.0, f).unwrap());
            let _ = black_box(roots::newton(1.0, 2.0, 1.5, |x| (f(x), 2.0 * x)).unwrap());
            let _ = black_box(roots::minimize_brent(-2.0_f64, 5.0, |x| (x - 1.3).powi(2)).unwrap());

            // Fixed zero-alloc quadrature
            let _ = black_box(gauss_legendre_15(0.0, 1.0, |x| 1.0 / (1.0 + x * x)).unwrap());
            let _ = black_box(gauss_legendre_31(0.0, 1.0, |x| (-x * x).exp()).unwrap());
            let _ = black_box(clenshaw_curtis(0.0_f64, 1.0, 16, |x: f64| x.sin()).unwrap());

            // Interval arithmetic + batch hardware kernel + TaylorModel
            let _ = black_box(a * b);
            let _ = black_box(a + b);
            interval::mul_into(&lhs, &rhs, &mut out).unwrap();
            let dom = Interval::from_bounds(-0.25_f64, 0.25).unwrap();
            let tm = interval::TaylorModel::<f64, 5>::variable(dom).unwrap();
            let _ = black_box((tm * tm + tm).enclosure());

            // Complex64 arithmetic & elementaries
            let z1 = Complex64::new(0.25, -1.5);
            let z2 = Complex64::new(3.75, 0.125);
            let _ = black_box(z1 * z2);
            let _ = black_box(z1 / z2);
            let _ = black_box(z1.sin_cos());
            let _ = black_box(z1.powc(z2));
        },
    );
}

#[test]
fn zero_alloc_bs27_qr_anderson_colored_jacobian_hermite_event_and_vf3() {
    use broomstick::interpolation::{VectorFitting, VectorFittingOptions, VectorFittingWorkspace};
    use broomstick::roots::{
        AndersonVariant, ColoredSparseJacobian, CrossingDirection, HermiteEventLocator,
        QrAndersonAccelerator, QrAndersonOptions,
    };

    // 1. QrAndersonAccelerator warm loop.
    let mut qr_aa = QrAndersonAccelerator::new(
        8,
        4,
        QrAndersonOptions::default()
            .with_variant(AndersonVariant::TypeII)
            .with_max_cond(1e8),
    )
    .unwrap();
    let mut x_aa = [0.2_f64; 8];
    let mut g_aa = [0.0_f64; 8];
    let mut next_aa = [0.0_f64; 8];

    assert_zero_allocs("BS27 QrAndersonAccelerator warm loop", || {
        for _ in 0..48 {
            for i in 0..8 {
                g_aa[i] = 0.92 * x_aa[i] + 0.08 * (0.5 * x_aa[(i + 1) % 8]).cos();
            }
            let step = qr_aa.step_into(&x_aa, &g_aa, &mut next_aa).unwrap();
            black_box(step);
            x_aa.copy_from_slice(&next_aa);
        }
    });

    // 2. ColoredSparseJacobian warm loop.
    let row_ptr = [0_usize, 2, 5, 8, 10];
    let col_idx = [0_usize, 1, 0, 1, 2, 1, 2, 3, 2, 3];
    let mut colored = ColoredSparseJacobian::new(4, 4, &row_ptr, &col_idx).unwrap();
    let x_j = [0.1_f64, -0.2, 0.3, -0.4];
    let mut f_j = [0.0_f64; 4];
    let mut jac_j = [0.0_f64; 10];
    let res_fn = |v: &[f64], out: &mut [f64]| {
        out[0] = 2.0 * v[0] - v[1] + v[0] * v[0];
        out[1] = -v[0] + 2.0 * v[1] - v[2];
        out[2] = -v[1] + 2.0 * v[2] - v[3];
        out[3] = -v[2] + 2.0 * v[3] + v[3] * v[3];
    };
    res_fn(&x_j, &mut f_j);

    assert_zero_allocs("BS27 ColoredSparseJacobian compute_into", || {
        for _ in 0..32 {
            colored
                .compute_into(&x_j, &f_j, &mut jac_j, res_fn)
                .unwrap();
            black_box(&jac_j);
        }
    });

    // 3. HermiteEventLocator warm search loop.
    let mut locator = HermiteEventLocator::new(1, 1e-12).unwrap();
    let y0 = [-0.5_f64];
    let dy0 = [0.25_f64];
    let y1 = [0.75_f64];
    let dy1 = [3.25_f64];

    assert_zero_allocs("BS27 HermiteEventLocator locate_crossing", || {
        for _ in 0..32 {
            let c = locator
                .locate_crossing(
                    0.0,
                    1.0,
                    &y0,
                    &dy0,
                    &y1,
                    &dy1,
                    CrossingDirection::Rising,
                    |_, y| y[0],
                )
                .unwrap();
            black_box(c);
        }
    });

    // 4. VF3 VectorFittingWorkspace + VectorFitting::fit_into & eval_into zero-alloc warm sweeps.
    let omegas: Vec<f64> = (1..=40).map(|k| (k as f64) * 0.5).collect();
    let p1 = Complex64::new(-1.0, 5.0);
    let p2 = Complex64::new(-1.0, -5.0);
    let r1 = Complex64::new(1.0, 0.5);
    let r2 = Complex64::new(1.0, -0.5);
    let h0: Vec<Complex64> = omegas
        .iter()
        .map(|&w| {
            let s = Complex64::new(0.0, w);
            Complex64::from_real(0.1) + r1 / (s - p1) + r2 / (s - p2)
        })
        .collect();
    let h1: Vec<Complex64> = omegas
        .iter()
        .map(|&w| {
            let s = Complex64::new(0.0, w);
            Complex64::from_real(-0.05) + r2 / (s - p1) + r1 / (s - p2)
        })
        .collect();
    let slices: [&[Complex64]; 2] = [&h0, &h1];

    let opts = VectorFittingOptions::default()
        .with_order(2)
        .with_max_iters(10);
    let mut vf_ws = VectorFittingWorkspace::new(omegas.len(), 2).unwrap();
    let mut vf_model = VectorFitting::with_capacity(2, 2).unwrap();
    let mut eval_out = [Complex64::ZERO; 2];

    assert_zero_allocs("BS27 VF3 fit_into + eval_into warm sweeps", || {
        for _ in 0..4 {
            VectorFitting::fit_into(&omegas, &slices, opts, &mut vf_ws, &mut vf_model).unwrap();
            vf_model
                .eval_into(Complex64::new(0.0, 4.5), &mut eval_out)
                .unwrap();
            black_box(&eval_out);
        }
    });

    assert!(vf_model.is_stable());
    assert!(vf_model.max_rel_error() < 1e-6);
}

#[test]
fn bs33_compression_warm_loops_perform_zero_heap_allocations() {
    use broomstick::compress::{
        CompressWorkspace, ErrorBound, LosslessFloatStream, LosslessPredictor, ZfpCompressor,
    };

    const N: usize = 4096;

    let src64: Vec<f64> = (0..N)
        .map(|i| {
            let t = (i as f64) * 0.001;
            t.sin() + 0.3 * (2.5 * t).cos() + 0.1 * (-0.5 * t).exp()
        })
        .collect();
    let src32: Vec<f32> = src64.iter().map(|&v| v as f32).collect();

    let mut ws = CompressWorkspace::new();
    let mut zfp_buf = vec![0_u8; ZfpCompressor::max_compressed_len_f64(N)];
    let mut ll_buf = vec![0_u8; LosslessFloatStream::max_compressed_len_f64(N)];
    let mut zfp_buf32 = vec![0_u8; ZfpCompressor::max_compressed_len_f32(N)];
    let mut ll_buf32 = vec![0_u8; LosslessFloatStream::max_compressed_len_f32(N)];
    let mut out64 = vec![0.0_f64; N];
    let mut out32 = vec![0.0_f32; N];

    let zfp = ZfpCompressor::with_abs_error(1e-6).unwrap();
    let lossless = LosslessFloatStream::new();

    assert_zero_allocs("BS33 core ZfpCompressor f64/f32 warm encode+decode", || {
        let w64 = zfp
            .compress_f64_into(&src64, &mut zfp_buf, &mut ws)
            .unwrap();
        let d64 = ZfpCompressor::decompress_f64_into(&zfp_buf[..w64], &mut out64, &mut ws).unwrap();
        black_box(d64);

        let w32 = zfp
            .compress_f32_into(&src32, &mut zfp_buf32, &mut ws)
            .unwrap();
        let d32 =
            ZfpCompressor::decompress_f32_into(&zfp_buf32[..w32], &mut out32, &mut ws).unwrap();
        black_box(d32);
    });

    assert_zero_allocs(
        "BS33 core LosslessFloatStream f64/f32 warm encode+decode",
        || {
            let w64 = lossless
                .compress_f64_into(&src64, &mut ll_buf, &mut ws)
                .unwrap();
            let d64 = LosslessFloatStream::decompress_f64_into(&ll_buf[..w64], &mut out64, &mut ws)
                .unwrap();
            black_box(d64);

            let w32 = lossless
                .compress_f32_into(&src32, &mut ll_buf32, &mut ws)
                .unwrap();
            let d32 =
                LosslessFloatStream::decompress_f32_into(&ll_buf32[..w32], &mut out32, &mut ws)
                    .unwrap();
            black_box(d32);
        },
    );

    assert_zero_allocs(
        "BS33 simd::compress ZFP + Lossless warm encode+decode",
        || {
            let w64 = simd::compress::zfp_compress_f64_into(
                ErrorBound::Abs(1e-6),
                &src64,
                &mut zfp_buf,
                &mut ws,
            )
            .unwrap();
            let d64 = simd::compress::zfp_decompress_f64_into(&zfp_buf[..w64], &mut out64, &mut ws)
                .unwrap();
            black_box(d64);

            let wl64 = simd::compress::lossless_compress_f64_into(
                LosslessPredictor::Auto,
                &src64,
                &mut ll_buf,
                &mut ws,
            )
            .unwrap();
            let dl64 =
                simd::compress::lossless_decompress_f64_into(&ll_buf[..wl64], &mut out64, &mut ws)
                    .unwrap();
            black_box(dl64);
        },
    );

    for i in 0..N {
        assert_eq!(src64[i].to_bits(), out64[i].to_bits());
    }
}

#[test]
fn bs34_sparse_pce_warm_loops_perform_zero_heap_allocations() {
    use broomstick::stats::{
        DistributionSpec, SparsePce, SparsePceDesign, SparsePceMethod, SparsePceOptions,
        SparseTruncation,
    };

    const D: usize = 50;
    const N_MC: usize = 8192;

    let specs = [DistributionSpec::standard_normal(); D];
    let inv_sqrt2 = core::f64::consts::FRAC_1_SQRT_2;

    let pvt_model = |z: &[f64]| {
        let h2_z0 = (z[0] * z[0] - 1.0) * inv_sqrt2;
        let h2_z2 = (z[2] * z[2] - 1.0) * inv_sqrt2;
        1.25 + 0.48 * z[0] - 0.35 * z[1]
            + 0.24 * h2_z2
            + 0.18 * z[0] * z[1]
            + 0.14 * z[3] * (0.35 * z[4]).cos()
            + 0.09 * h2_z0 * z[2]
            + 0.06 * z[1] * z[2] * z[3]
    };

    let opts = SparsePceOptions::default()
        .with_method(SparsePceMethod::AdaptiveLar)
        .with_truncation(SparseTruncation::HyperbolicCross {
            degree: 3,
            q_norm: 1.0,
            max_interaction: Some(2),
        })
        .with_adaptive_enrichment(6, 6, 0.85, Some(3))
        .with_max_active_terms(48);

    let pce = SparsePce::fit_sparse_model(
        &specs,
        &opts,
        SparsePceDesign::Sobol64 { seed: 2026_0534 },
        220,
        pvt_model,
    )
    .unwrap();

    let mut ws = pce.new_workspace();
    let mut query = [0.0_f64; D];
    query[0] = 0.7;
    query[1] = -0.4;
    query[2] = 0.9;
    query[3] = -0.6;
    query[4] = 0.3;

    let mut grad = [0.0_f64; D];
    let mut sample_buf = vec![0.0_f64; N_MC];
    let probs = [0.01, 0.05, 0.50, 0.95, 0.99];
    let mut quantiles = [0.0_f64; 5];

    assert_zero_allocs(
        "BS34 SparsePce 50D eval + gradient + surrogate MC + quantiles",
        || {
            for _ in 0..64 {
                let y = pce.eval_with_workspace(&query, &mut ws).unwrap();
                black_box(y);

                pce.gradient_with_workspace(&query, &mut grad, &mut ws)
                    .unwrap();
                black_box(&grad);
            }

            pce.sample_surrogate_into(0xB534_0001, &mut sample_buf, &mut ws)
                .unwrap();
            black_box(sample_buf[0]);

            pce.surrogate_quantiles_with_workspace(
                &probs,
                &mut quantiles,
                0xB534_0002,
                &mut sample_buf,
                &mut ws,
            )
            .unwrap();
            black_box(&quantiles);
        },
    );

    assert!(quantiles[0] < quantiles[2] && quantiles[2] < quantiles[4]);
}

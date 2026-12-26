//! Counting-allocator verification ensuring zero heap allocations (`alloc_count == 0`)
//! across all post-init `broomstick` hot kernels (`simd::elem`, `dot2`, `Sobol`, `OwenSobol`,
//! `GaussianProcess`, `GradientEnhancedGp`, `Ehvi2dCache`, `Ehvi3dCache`, `QnehviWorkspace`,
//! `NutsWorkspace`, `MultiTaylorModel`, and `ReverseTape`).

#![cfg(all(feature = "full", feature = "std"))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use broomstick::differentiation::{ReverseTape, TapeNode};
use broomstick::interpolation::{GaussianProcess, GpKernel, GradientEnhancedGp};
use broomstick::interval::{Interval, MultiTaylorModel};
use broomstick::simd;
use broomstick::stats::acquisition::{Ehvi2dCache, Ehvi3dCache, ObjectiveSense, QnehviWorkspace};
use broomstick::stats::mcmc::{NutsWorkspace, nuts_step_with_workspace};
use broomstick::stats::qmc::{OwenSobol, OwenSobolFixed, Sobol, SobolFixed};
use broomstick::sum::{Neumaier, SumAlgorithm, dot2};

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

struct CountingAlloc;

// SAFETY: Delegates directly to `std::alloc::System` and only increments a
// thread-local counter when tracking is enabled.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACKING.with(|t| {
            if t.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
            }
        });

        // SAFETY: Forwarding directly to `System::alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarding directly to `System::dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACKING.with(|t| {
            if t.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
            }
        });

        // SAFETY: Forwarding directly to `System::realloc`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn assert_zero_allocs<T>(label: &str, f: impl FnOnce() -> T) -> T {
    ALLOC_COUNT.with(|c| c.set(0));
    TRACKING.with(|t| t.set(true));

    let out = f();

    TRACKING.with(|t| t.set(false));
    let allocs = ALLOC_COUNT.with(Cell::get);

    assert_eq!(
        allocs, 0,
        "{label}: expected 0 heap allocations in hot loop, observed {allocs}"
    );

    out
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

//! Integration tests for BS32 GP: incremental O(n^2) Cholesky append
//! (`append_observation` / `append_observations`) parity vs full refit, and
//! inducing-point `SparseGp` (FITC and Nyström/SoR) scaling to n = 10,000+
//! with zero-allocation predictions.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use broomstick_interpolation::{
    GaussianProcess, GpKernel, SparseGp, SparseGpMethod, select_inducing_farthest,
};

struct CountingAlloc;

thread_local! {
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: delegates directly to `System` allocator while counting allocations
// on the current thread so parallel test threads do not interfere.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get() + 1));
        // SAFETY: forwards to global `System` allocator with identical layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwards to global `System` allocator with identical pointer/layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get() + 1));
        // SAFETY: forwards to global `System` allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn alloc_count() -> usize {
    THREAD_ALLOCS.with(Cell::get)
}

fn synthetic_target(x: &[f64]) -> f64 {
    (1.5 * x[0]).sin() * (0.9 * x[1]).cos() + 0.3 * x[0] * x[1] - 0.2 * x[1] * x[1]
}

#[test]
fn incremental_gp_append_matches_full_refit_to_1e_12() {
    let n_init = 20_usize;
    let n_single = 25_usize;
    let n_batch = 15_usize;
    let total = n_init + n_single + n_batch;

    let mut pts = Vec::with_capacity(total);
    let mut vals = Vec::with_capacity(total);

    for i in 0..total {
        let t = (i as f64) * 0.618_033_988_75;
        let x0 = (t * 2.1).fract() * 2.0 - 1.0;
        let x1 = ((i as f64 + 0.5) / (total as f64)) * 2.0 - 1.0;
        let p = [x0, x1];
        vals.push(synthetic_target(&p));
        pts.push(p);
    }

    let kernels = [
        GpKernel::SquaredExponential {
            length_scale: 0.75,
            variance: 1.4,
        },
        GpKernel::Matern52 {
            length_scale: 0.65,
            variance: 1.1,
        },
        GpKernel::ArdMatern32 {
            length_scales: vec![0.55, 0.95],
            variance: 0.9,
        },
    ];

    for kernel in kernels {
        let noise = 1e-4_f64;
        let init_refs: Vec<&[f64]> = pts[..n_init].iter().map(|p| p.as_slice()).collect();
        let mut gp =
            GaussianProcess::fit(&init_refs, &vals[..n_init], kernel.clone(), noise).unwrap();

        // 1. Sequential rank-1 appends.
        for i in n_init..(n_init + n_single) {
            gp.append_observation(&pts[i], vals[i]).unwrap();
        }

        // 2. Multi-observation block append.
        let batch_refs: Vec<&[f64]> = pts[(n_init + n_single)..]
            .iter()
            .map(|p| p.as_slice())
            .collect();
        gp.append_observations(&batch_refs, &vals[(n_init + n_single)..])
            .unwrap();

        // 3. Compare against full O(n^3) refit on all `total` points.
        let all_refs: Vec<&[f64]> = pts.iter().map(|p| p.as_slice()).collect();
        let full = GaussianProcess::fit(&all_refs, &vals, kernel, noise).unwrap();

        assert_eq!(gp.len(), full.len());
        assert!((gp.prior_mean() - full.prior_mean()).abs() < 1e-14);
        assert!(
            (gp.log_marginal_likelihood() - full.log_marginal_likelihood()).abs()
                <= 1e-12 * full.log_marginal_likelihood().abs().max(1.0),
            "LML mismatch: {} vs {}",
            gp.log_marginal_likelihood(),
            full.log_marginal_likelihood()
        );

        for (a, b) in gp.cholesky_factor().iter().zip(full.cholesky_factor()) {
            assert!(
                (a - b).abs() <= 1e-12 * b.abs().max(1.0),
                "Cholesky L mismatch: {a} vs {b}"
            );
        }

        let alpha_scale = full
            .alpha()
            .iter()
            .fold(1.0_f64, |acc, &v| acc.max(v.abs()));

        for (a, b) in gp.alpha().iter().zip(full.alpha()) {
            assert!(
                (a - b).abs() <= 1e-12 * alpha_scale,
                "alpha mismatch: {a} vs {b} (scale={alpha_scale})"
            );
        }

        for q in [[0.12, -0.34], [-0.71, 0.45], [0.88, 0.62]] {
            let p_inc = gp.predict(&q).unwrap();
            let p_ref = full.predict(&q).unwrap();

            assert!((p_inc.mean - p_ref.mean).abs() < 1e-12);
            assert!((p_inc.variance - p_ref.variance).abs() < 1e-12);
        }

        // Verify atomicity on bad input (wrong dimension leaves GP unchanged).
        let snap_len = gp.len();
        let snap_lml = gp.log_marginal_likelihood();
        assert!(gp.append_observation(&[0.5], 1.0).is_err());
        assert_eq!(gp.len(), snap_len);
        assert_eq!(gp.log_marginal_likelihood(), snap_lml);
    }
}

#[test]
fn sparse_gp_exact_limit_and_10k_observations_fitc_nystrom_zero_alloc_predict() {
    let kernel = GpKernel::Matern52 {
        length_scale: 0.6,
        variance: 1.2,
    };
    let noise = 1e-2_f64;

    // 1. Exact limit check: when inducing points Z == X (m == n), FITC matches exact GP!
    let mut small_pts = Vec::new();
    let mut small_vals = Vec::new();

    for i in 0..32_usize {
        let x0 = ((i % 8) as f64) / 7.0 * 2.0 - 1.0;
        let x1 = ((i / 8) as f64) / 3.0 * 2.0 - 1.0;
        let p = [x0, x1];
        small_vals.push(synthetic_target(&p));
        small_pts.push(p);
    }

    let small_refs: Vec<&[f64]> = small_pts.iter().map(|p| p.as_slice()).collect();
    let exact_gp = GaussianProcess::fit(&small_refs, &small_vals, kernel.clone(), noise).unwrap();
    let fitc_exact = SparseGp::fit(
        &small_refs,
        &small_vals,
        &small_refs,
        kernel.clone(),
        noise,
        SparseGpMethod::Fitc,
    )
    .unwrap();

    assert!(
        (fitc_exact.log_marginal_likelihood() - exact_gp.log_marginal_likelihood()).abs() < 1e-7
    );

    for q in [[0.15, -0.25], [-0.4, 0.7], [0.85, 0.1]] {
        let pe = exact_gp.predict(&q).unwrap();
        let pf = fitc_exact.predict(&q).unwrap();

        assert!((pe.mean - pf.mean).abs() < 1e-8);
        assert!((pe.variance - pf.variance).abs() < 1e-8);
    }

    // 2. Large-scale n = 10,000 observations with m = 64 inducing points for BOTH FITC & Nystrom!
    let n = 10_000_usize;
    let m = 64_usize;
    let mut pts = Vec::with_capacity(n);
    let mut vals = Vec::with_capacity(n);
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;

    for _ in 0..n {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let u0 = ((state >> 11) as f64) * 1.110_223_024_625_156_5e-16;
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let u1 = ((state >> 11) as f64) * 1.110_223_024_625_156_5e-16;
        let p = [2.0 * u0 - 1.0, 2.0 * u1 - 1.0];
        vals.push(synthetic_target(&p));
        pts.push(p);
    }

    let pt_refs: Vec<&[f64]> = pts.iter().map(|p| p.as_slice()).collect();
    let inducing = select_inducing_farthest(&pt_refs, m).unwrap();
    let ind_refs: Vec<&[f64]> = inducing.iter().map(Vec::as_slice).collect();

    let fitc = SparseGp::fit(
        &pt_refs,
        &vals,
        &ind_refs,
        kernel.clone(),
        1e-3,
        SparseGpMethod::Fitc,
    )
    .unwrap();
    let nystrom = SparseGp::fit(
        &pt_refs,
        &vals,
        &ind_refs,
        kernel,
        1e-3,
        SparseGpMethod::Nystrom,
    )
    .unwrap();

    assert_eq!(fitc.n_observations(), n);
    assert_eq!(fitc.num_inducing(), m);

    let mut ws = fitc.new_workspace();
    let test_queries = [
        [0.0, 0.0],
        [0.5, -0.5],
        [-0.7, 0.3],
        [0.8, 0.8],
        [-0.2, -0.8],
    ];

    // Warm up workspace and verify zero allocations on predictions!
    let _ = fitc
        .predict_with_workspace(&test_queries[0], &mut ws)
        .unwrap();
    let before = alloc_count();

    for q in &test_queries {
        let truth = synthetic_target(q);
        let pf = fitc.predict_with_workspace(q, &mut ws).unwrap();
        let pn = nystrom.predict_with_workspace(q, &mut ws).unwrap();
        let pm = fitc.predict_mean(q).unwrap();

        assert!((pf.mean - pm).abs() < 1e-13);
        assert!(
            (pf.mean - truth).abs() < 1e-2,
            "FITC 10k mean error too large: {} vs {truth}",
            pf.mean
        );
        assert!(
            (pn.mean - truth).abs() < 1e-2,
            "Nystrom 10k mean error too large: {} vs {truth}",
            pn.mean
        );
        assert!(pf.variance >= 0.0 && pn.variance >= 0.0);
    }

    assert_eq!(
        alloc_count() - before,
        0,
        "SparseGp::predict_with_workspace and predict_mean must allocate 0 times"
    );
}

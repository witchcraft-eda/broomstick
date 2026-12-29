//! Counting-allocator verification ensuring strictly zero warm-loop heap
//! allocations (`alloc_count == 0`) for `QrAndersonAccelerator` (Type-I &
//! Type-II, including QR column drops), `ColoredSparseJacobian`, and
//! `HermiteEventLocator`.

#![cfg(feature = "std")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use broomstick_roots::{
    AndersonVariant, ColoredSparseJacobian, CrossingDirection, EisenstatWalkerForcing,
    HermiteEventLocator, QrAndersonAccelerator, QrAndersonOptions, SwitchedEvolutionRelaxation,
};

struct CountingAlloc;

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

// SAFETY: Delegates directly to `std::alloc::System` while updating thread-local counters.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY: Caller upholds `GlobalAlloc::alloc` preconditions.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY: Caller upholds `GlobalAlloc::alloc_zeroed` preconditions.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        // SAFETY: Caller upholds `GlobalAlloc::realloc` preconditions.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Caller upholds `GlobalAlloc::dealloc` preconditions.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

struct TrackingGuard;

impl Drop for TrackingGuard {
    fn drop(&mut self) {
        TRACKING.with(|t| t.set(false));
    }
}

fn assert_zero_allocs<R>(label: &str, f: impl FnOnce() -> R) -> R {
    ALLOC_COUNT.with(|c| c.set(0));
    TRACKING.with(|t| t.set(true));
    let guard = TrackingGuard;
    let out = f();
    let count = ALLOC_COUNT.with(Cell::get);
    drop(guard);

    assert_eq!(
        count, 0,
        "warm loop `{label}` performed {count} unexpected heap allocation(s)"
    );

    out
}

#[test]
fn qr_anderson_warm_loops_allocate_zero_bytes() {
    const DIM: usize = 10;

    let mut acc_t2 = QrAndersonAccelerator::new(
        DIM,
        5,
        QrAndersonOptions::default()
            .with_variant(AndersonVariant::TypeII)
            .with_beta(0.9)
            .with_max_cond(1e8),
    )
    .unwrap();

    let mut acc_t1 = QrAndersonAccelerator::new(
        DIM,
        5,
        QrAndersonOptions::default()
            .with_variant(AndersonVariant::TypeI)
            .with_beta(0.9)
            .with_max_cond(1e8),
    )
    .unwrap();

    let mut x = [0.25_f64; DIM];
    let mut g = [0.0_f64; DIM];
    let mut next_x = [0.0_f64; DIM];

    assert_zero_allocs("QrAndersonAccelerator Type-II warm loop", || {
        for _ in 0..80 {
            for i in 0..DIM {
                let left = x[(i + DIM - 1) % DIM];
                let right = x[(i + 1) % DIM];
                g[i] = 0.94 * x[i] + 0.06 * (0.4 * x[i] + 0.2 * right - 0.1 * left).tanh();
            }

            let step = acc_t2.step_into(&x, &g, &mut next_x).unwrap();
            black_box(step);
            x.copy_from_slice(&next_x);
        }
    });

    x = [0.25_f64; DIM];

    assert_zero_allocs("QrAndersonAccelerator Type-I warm loop", || {
        for _ in 0..80 {
            for i in 0..DIM {
                let left = x[(i + DIM - 1) % DIM];
                let right = x[(i + 1) % DIM];
                g[i] = 0.94 * x[i] + 0.06 * (0.4 * x[i] + 0.2 * right - 0.1 * left).tanh();
            }

            let step = acc_t1.step_into(&x, &g, &mut next_x).unwrap();
            black_box(step);
            x.copy_from_slice(&next_x);
        }
    });

    // Near-collinear inputs triggering QR column drops must also stay zero-alloc.
    acc_t2.reset();
    let mut f_collinear = [0.0_f64; DIM];

    assert_zero_allocs(
        "QrAndersonAccelerator near-collinear QR column drops",
        || {
            for k in 0..20 {
                x[0] = k as f64;
                x[1] = (k as f64) * 1e-11;
                f_collinear[0] = 10.0 - 0.5 * (k as f64);
                f_collinear[1] = (k as f64) * 1e-12;

                let step = acc_t2
                    .step_residual_into(&x, &f_collinear, &mut next_x)
                    .unwrap();
                black_box(step);
            }
        },
    );

    assert!(acc_t2.column_drops() > 0);
}

#[test]
fn colored_jacobian_hermite_locator_forcing_and_ser_allocate_zero_bytes() {
    // 1. ColoredSparseJacobian on a 20-node tridiagonal CSR stencil.
    const N: usize = 20;
    let mut row_ptr = Vec::with_capacity(N + 1);
    let mut col_idx = Vec::new();
    row_ptr.push(0);

    for i in 0..N {
        if i > 0 {
            col_idx.push(i - 1);
        }
        col_idx.push(i);
        if i + 1 < N {
            col_idx.push(i + 1);
        }
        row_ptr.push(col_idx.len());
    }

    let mut colored = ColoredSparseJacobian::new(N, N, &row_ptr, &col_idx).unwrap();
    let x = [0.2_f64; N];
    let mut f_base = [0.0_f64; N];
    let mut jac_vals = vec![0.0_f64; col_idx.len()];

    let residual = |v: &[f64], out: &mut [f64]| {
        for i in 0..N {
            let left = if i > 0 { v[i - 1] } else { 0.0 };
            let right = if i + 1 < N { v[i + 1] } else { 0.0 };
            out[i] = 2.0 * v[i] - left - right + 0.1 * v[i] * v[i] * v[i];
        }
    };
    residual(&x, &mut f_base);

    assert_zero_allocs("ColoredSparseJacobian compute_into", || {
        for _ in 0..32 {
            colored
                .compute_into(&x, &f_base, &mut jac_vals, residual)
                .unwrap();
            black_box(&jac_vals);
        }
    });

    // 2. HermiteEventLocator single and multi-event search loops.
    let mut locator = HermiteEventLocator::new(2, 1e-12).unwrap();
    let t0 = 0.525_f64;
    let t1 = 0.5275_f64;
    let y0 = [t0.sin(), t0.cos()];
    let dy0 = [t0.cos(), -t0.sin()];
    let y1 = [t1.sin(), t1.cos()];
    let dy1 = [t1.cos(), -t1.sin()];
    let dirs = [CrossingDirection::Rising, CrossingDirection::Falling];

    assert_zero_allocs("HermiteEventLocator locate_crossing + earliest", || {
        for _ in 0..64 {
            let c1 = locator
                .locate_crossing(
                    t0,
                    t1,
                    &y0,
                    &dy0,
                    &y1,
                    &dy1,
                    CrossingDirection::Rising,
                    |_, y| y[0] - 0.503,
                )
                .unwrap();
            let c2 =
                locator
                    .locate_earliest_crossing(t0, t1, &y0, &dy0, &y1, &dy1, &dirs, |idx, _, y| {
                        match idx {
                            0 => y[0] - 0.503,
                            _ => y[1] - 0.865,
                        }
                    })
                    .unwrap();
            black_box((c1, c2));
        }
    });

    // 3. Eisenstat–Walker forcing and SER controller.
    let ew = EisenstatWalkerForcing::choice2();
    let mut ser = SwitchedEvolutionRelaxation::new(0.1, 1e-4, 100.0).unwrap();

    assert_zero_allocs(
        "EisenstatWalkerForcing + SwitchedEvolutionRelaxation",
        || {
            let mut eta = 0.5;
            let mut res_prev = 1.0;

            for k in 1..=32 {
                let res_curr = res_prev * (0.4 + 0.01 * (k as f64));
                eta = ew.next_forcing_term(res_prev, res_curr, eta);
                let dt = ser.next_dt(res_curr).unwrap();
                black_box((eta, dt));
                res_prev = res_curr;
            }
        },
    );
}

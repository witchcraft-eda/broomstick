//! Counting-allocator verification ensuring `MultiTaylorModel` performs zero
//! heap allocations in `poly_enclosure`, `enclosure`, `eval_point`, and all
//! `*_into` hot operations, and zero metadata allocations in `Add`/`Sub`/`Mul`/`scale`.
#![cfg(feature = "alloc")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use broomstick_interval::{Interval, MultiTaylorModel};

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

fn count_allocs<T>(f: impl FnOnce() -> T) -> (T, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    TRACKING.with(|t| t.set(true));

    let out = f();

    TRACKING.with(|t| t.set(false));
    let allocs = ALLOC_COUNT.with(Cell::get);

    (out, allocs)
}

#[test]
fn multi_taylor_hot_ops_perform_zero_metadata_and_zero_into_allocations() {
    let dom = [
        Interval::from_bounds(-1.0_f64, 1.5).unwrap(),
        Interval::from_bounds(0.25, 2.0).unwrap(),
        Interval::from_bounds(-0.5, 0.75).unwrap(),
        Interval::from_bounds(0.1, 0.9).unwrap(),
    ];
    let [x, y, z, w] = MultiTaylorModel::<f64, 4, 4>::variables(dom).unwrap();

    // Build two non-trivial degree-4 models with nonzero remainders.
    let a = (&(&x * &y) + &(&z * &w)).add_remainder(Interval::from_bounds(-1e-6, 1e-6).unwrap());
    let b = (&(&x - &z) * &(&y + &w)).add_remainder(Interval::from_bounds(-2e-6, 3e-6).unwrap());
    let mut out = MultiTaylorModel::<f64, 4, 4>::constant(0.0).unwrap();
    let factor = Interval::from_bounds(0.75, 1.25).unwrap();

    // 1. Strictly 0 total heap allocations for poly_enclosure, enclosure, eval_point, and *_into.
    let (_, allocs) = count_allocs(|| {
        for _ in 0..8 {
            let _ = a.poly_enclosure();
            let _ = a.enclosure();
            let _ = a.eval_point([0.2, -0.3, 0.5, -0.1]).unwrap();
            a.add_into(&b, &mut out);
            a.sub_into(&b, &mut out);
            a.mul_into(&b, &mut out);
            a.scale_into(factor, &mut out);
            a.neg_into(&mut out);
        }
    });
    assert_eq!(
        allocs, 0,
        "expected 0 heap allocations in MultiTaylorModel zero-alloc hot ops, observed {allocs}"
    );

    // 2. Strictly 1 heap allocation per allocating operator (ONLY the output Vec<F>, 0 metadata allocs!).
    let (sum_res, allocs_add) = count_allocs(|| &a + &b);
    assert_eq!(
        allocs_add, 1,
        "Add allocated {allocs_add} times (expected 1)"
    );
    assert!(!sum_res.enclosure().is_empty());

    let (sub_res, allocs_sub) = count_allocs(|| &a - &b);
    assert_eq!(
        allocs_sub, 1,
        "Sub allocated {allocs_sub} times (expected 1)"
    );
    assert!(!sub_res.enclosure().is_empty());

    let (mul_res, allocs_mul) = count_allocs(|| &a * &b);
    assert_eq!(
        allocs_mul, 1,
        "Mul allocated {allocs_mul} times (expected 1)"
    );
    assert!(!mul_res.enclosure().is_empty());

    let (scale_res, allocs_scale) = count_allocs(|| a.scale(factor));
    assert_eq!(
        allocs_scale, 1,
        "scale allocated {allocs_scale} times (expected 1)"
    );
    assert!(!scale_res.enclosure().is_empty());
}

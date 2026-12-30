//! Integration tests for BS32 QMC: 1024D Joe–Kuo `u64` Sobol (`Sobol64`),
//! `Rank1Lattice`, `InterlacedLattice`, zero-alloc SIMD `next_batch_into`,
//! high-D 2D projection uniformity, and QMC vs MC convergence.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use broomstick_stats::qmc::{
    InterlacedLattice, MAX_SOBOL_DIM, Rank1Lattice, Sobol, Sobol64, Sobol64Fixed, SobolFixed,
    owen_scramble_u64,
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

#[test]
fn sobol64_1024d_high_dim_2d_projections_and_u64_seek() {
    assert_eq!(MAX_SOBOL_DIM, 1024);

    // 1. Generate 4096 points in full 1024D via Sobol64::next_batch_into with ZERO allocations.
    let n = 4096_usize;
    let dim = 1024_usize;
    let mut sobol64 = Sobol64::new(dim).unwrap();
    let mut buf = vec![0.0_f64; n * dim];

    let before = alloc_count();
    let written = sobol64.next_batch_into(&mut buf).unwrap();
    assert_eq!(
        alloc_count() - before,
        0,
        "Sobol64::next_batch_into must allocate 0 times"
    );
    assert_eq!(written, n);
    assert_eq!(sobol64.index(), n as u64);

    // 2. Verify exact 16x16 2D projection uniformity (expected 16 points per cell, 0 deviation!)
    //    across low, mid, and high dimensions including (500, 501) and (1022, 1023)!
    let pairs = [
        (0_usize, 1_usize),
        (10, 11),
        (20, 21),
        (50, 51),
        (250, 251),
        (500, 501),
        (750, 751),
        (1022, 1023),
        (100, 900),
    ];

    for (d1, d2) in pairs {
        let mut grid = [[0_usize; 16]; 16];

        for i in 0..n {
            let x = buf[i * dim + d1];
            let y = buf[i * dim + d2];
            assert!((0.0..1.0).contains(&x) && (0.0..1.0).contains(&y));

            let gx = ((x * 16.0) as usize).min(15);
            let gy = ((y * 16.0) as usize).min(15);
            grid[gx][gy] += 1;
        }

        for row in &grid {
            for &cnt in row {
                assert_eq!(
                    cnt, 16,
                    "2D projection ({d1}, {d2}) non-uniform cell count {cnt} != 16"
                );
            }
        }
    }

    // 3. Verify u64 indexing far beyond u32::MAX (index = 2^40) with full 53-bit precision!
    let huge_idx = (1_u64 << 40) + 123_456_789;
    let mut s_a = Sobol64::new(16).unwrap();
    let mut s_b = Sobol64::new(16).unwrap();
    let mut p_a = [0.0_f64; 16];
    let mut p_b = [0.0_f64; 16];

    s_a.seek(huge_idx - 1);
    s_a.next_into(&mut p_a).unwrap();
    s_a.next_into(&mut p_a).unwrap();

    s_b.seek(huge_idx);
    s_b.next_into(&mut p_b).unwrap();

    assert_eq!(p_a, p_b);

    // Coordinate 0 at Gray-code index 2^40 has g(2^40) = 2^40 ^ 2^39, i.e.,
    // 2^-41 + 2^-40 = 3 * 2^-41 (strictly beyond 32-bit u32 resolution!).
    let mut s_hi = Sobol64Fixed::<4>::new().unwrap();
    s_hi.seek(1_u64 << 40);
    let pt0 = s_hi.next_point();
    let pt1 = s_hi.next_point();
    assert_ne!(pt0[0], pt1[0]);
    assert!((pt0[0] - 3.0 * 2.0_f64.powi(-41)).abs() < 1e-16);
}

#[test]
fn owen_scramble_u64_preserves_dyadic_net_and_batch_zero_allocs() {
    // 1. Verify owen_scramble_u64 is an exact bijection on top m bits for m = 1..=10.
    let seed = 0x1234_5678_9ABC_DEF0_u64;

    for m in 1..=10_u32 {
        let count = 1_usize << m;
        let mut seen = vec![false; count];

        for k in 0..count {
            let x = (k as u64) << (64 - m);
            let scrambled = owen_scramble_u64(x, seed);
            let bucket = (scrambled >> (64 - m)) as usize;
            assert!(!seen[bucket], "collision at m={m}, k={k}");
            seen[bucket] = true;
        }
    }

    // 2. Verify zero heap allocations on warm next_batch_into for Sobol, SobolFixed,
    //    Sobol64, Sobol64Fixed, Rank1Lattice, and InterlacedLattice.
    let dim = 32_usize;
    let batch_n = 256_usize;
    let mut buf = vec![0.0_f64; batch_n * dim];
    let mut fixed_buf = [[0.0_f64; 8]; 64];

    let mut sobol32 = Sobol::with_scramble(dim, 7).unwrap();
    let mut sobol64 = Sobol64::with_scramble(dim, 11).unwrap();
    let mut sobol32_f = SobolFixed::<8>::with_scramble(13).unwrap();
    let mut sobol64_f = Sobol64Fixed::<8>::with_scramble(17).unwrap();
    let mut lat = Rank1Lattice::with_shift(dim, 4096, 19).unwrap();
    let mut ilat = InterlacedLattice::with_digital_shift(dim, 12, 2, 23).unwrap();

    let before = alloc_count();

    assert_eq!(sobol32.next_batch_into(&mut buf).unwrap(), batch_n);
    assert_eq!(sobol64.next_batch_into(&mut buf).unwrap(), batch_n);
    sobol32_f.next_batch_into(&mut fixed_buf);
    sobol64_f.next_batch_into(&mut fixed_buf);
    assert_eq!(lat.next_batch_into(&mut buf).unwrap(), batch_n);
    assert_eq!(ilat.next_batch_into(&mut buf).unwrap(), batch_n);

    assert_eq!(
        alloc_count() - before,
        0,
        "all QMC next_batch_into calls must allocate 0 bytes"
    );
}

#[test]
fn qmc_sobol_lattice_and_interlaced_beat_mc_convergence() {
    // Smooth 4D test integrand: f(x) = prod_{j=0}^3 (1 + c_j * (x_j - 0.5)) * exp(0.5 * x_0)
    // Exact integral = 2 * (exp(0.5) - 1) * (1 + c_0 * ...).
    // Even cleaner: f(x) = prod_{j=0}^3 (0.5 + x_j) * exp(0.4 * x_0 * x_1) -> use separable
    // f(x) = prod_{j=0}^3 (exp(a_j * x_j) - 1) / a_j? No, f(x) = prod_{j=0}^3 exp(a_j * x_j)
    // has exact integral prod_{j=0}^3 (exp(a_j) - 1) / a_j!
    let a = [0.8_f64, -0.6, 0.5, -0.4];
    let exact: f64 = a.iter().map(|&aj| (aj.exp() - 1.0) / aj).product();
    let eval = |p: &[f64]| -> f64 {
        (a[0] * p[0]).exp() * (a[1] * p[1]).exp() * (a[2] * p[2]).exp() * (a[3] * p[3]).exp()
    };

    let n = 4096_usize;
    let mut buf = vec![0.0_f64; n * 4];

    // 1. Sobol64
    let mut sob = Sobol64::new(4).unwrap();
    sob.next_batch_into(&mut buf).unwrap();
    let est_sob: f64 = buf.as_chunks::<4>().0.iter().map(|p| eval(p)).sum::<f64>() / (n as f64);
    let err_sob = (est_sob - exact).abs();

    // 2. CBC shifted Rank1Lattice
    let mut lat = Rank1Lattice::cbc(4, n, Some(99)).unwrap();
    lat.next_batch_into(&mut buf).unwrap();
    let est_lat: f64 = buf.as_chunks::<4>().0.iter().map(|p| eval(p)).sum::<f64>() / (n as f64);
    let err_lat = (est_lat - exact).abs();

    // 3. Order-2 InterlacedLattice
    let mut ilat = InterlacedLattice::new(4, 12, 2).unwrap();
    ilat.next_batch_into(&mut buf).unwrap();
    let est_ilat: f64 = buf.as_chunks::<4>().0.iter().map(|p| eval(p)).sum::<f64>() / (n as f64);
    let err_ilat = (est_ilat - exact).abs();

    // 4. Pseudo-random MC reference (SplitMix64)
    let mut rng = 0xCAFE_BABE_1234_5678_u64;
    let mut next_u = || -> f64 {
        rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (((z ^ (z >> 31)) >> 11) as f64) * 1.110_223_024_625_156_5e-16
    };
    let mut mc_sum = 0.0_f64;

    for _ in 0..n {
        let p = [next_u(), next_u(), next_u(), next_u()];
        mc_sum += eval(&p);
    }

    let err_mc = (mc_sum / (n as f64) - exact).abs();

    assert!(
        err_sob < 5e-4,
        "Sobol64 4D error {err_sob:e} too large (mc={err_mc:e})"
    );
    assert!(
        err_lat < 1e-3,
        "Rank1Lattice 4D error {err_lat:e} too large (mc={err_mc:e})"
    );
    assert!(
        err_ilat < 5e-4,
        "InterlacedLattice 4D error {err_ilat:e} too large (mc={err_mc:e})"
    );
    assert!(
        err_sob < 0.25 * err_mc,
        "Sobol64 ({err_sob:e}) should strongly beat MC ({err_mc:e})"
    );
}

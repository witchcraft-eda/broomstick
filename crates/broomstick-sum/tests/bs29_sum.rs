//! BS29 verification for broomstick-sum: ReproBLAS AccSum bit-reproducibility across
//! arbitrary permutations & partition merges, IEEE exact rounding, Ozaki-I i8/bf16/f16
//! splitters, Ozaki-II CRT multi-prime INT8 reconstruction, and zero-alloc hot loops.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use broomstick_sum::*;

struct CountingAlloc;

thread_local! {
    static TRACK: Cell<bool> = const { Cell::new(false) };
    static COUNT: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: Delegates directly to System while recording allocations in TLS.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK.try_with(|t| {
            if t.get() {
                let _ = COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        // SAFETY: forwarded preconditions.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK.try_with(|t| {
            if t.get() {
                let _ = COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        // SAFETY: forwarded preconditions.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK.try_with(|t| {
            if t.get() {
                let _ = COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        // SAFETY: forwarded preconditions.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded preconditions.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn assert_zero_alloc<R>(f: impl FnOnce() -> R) -> R {
    COUNT.with(|c| c.set(0));
    TRACK.with(|t| t.set(true));

    let out = f();

    TRACK.with(|t| t.set(false));
    assert_eq!(COUNT.with(Cell::get), 0, "unexpected heap allocation");

    out
}

#[test]
fn acc_sum_is_bit_identical_across_permutations_and_thread_partitions() {
    // Ill-conditioned vector spanning 300+ orders of magnitude with exact cancellation.
    let base: Vec<f64> = vec![
        1.0e300,
        -1.0e300,
        1.0e100,
        -1.0e100,
        1.0e16,
        core::f64::consts::PI,
        -1.0e16,
        -core::f64::consts::E,
        1.0e-16,
        1.0e-200,
        f64::from_bits(1),
        -1.0e-200,
        1.0e-30,
        -1.0e-30,
        0.5,
        -0.25,
        1e-100,
        -1e-100,
        1e50,
        -1e50,
        0.125,
    ];

    let ref_bits = acc_sum(&base).to_bits();

    // Exact expected sum = pi - e + 1e-16 + 0.375 + 2^-1074.
    let expected = (core::f64::consts::PI - core::f64::consts::E) + 0.375 + 1.0e-16;
    assert!((f64::from_bits(ref_bits) - expected).abs() <= 2.0 * f64::EPSILON);

    // Deterministic Fisher-Yates shuffles across 64 permutations.
    let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
    let mut perm = base.clone();

    for _ in 0..64 {
        for i in (1..perm.len()).rev() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let j = (rng as usize) % (i + 1);
            perm.swap(i, j);
        }

        assert_eq!(acc_sum(&perm).to_bits(), ref_bits);
    }

    // Arbitrary parallel partition/merge trees (2, 3, 4, 7, 11 chunks + reverse tree merge).
    for parts in [2usize, 3, 4, 7, 11, 21] {
        let chunk_len = perm.len().div_ceil(parts);
        let mut locals: Vec<BinnedAccumulator> = perm
            .chunks(chunk_len)
            .map(|c| {
                let mut a = BinnedAccumulator::new();
                a.add_slice(c);
                a
            })
            .collect();

        // Forward merge.
        let mut fwd = BinnedAccumulator::new();
        for a in &locals {
            fwd.merge(a);
        }
        assert_eq!(fwd.finish().to_bits(), ref_bits);

        // Reverse merge.
        locals.reverse();
        let mut rev = BinnedAccumulator::new();
        for a in &locals {
            rev.merge(a);
        }
        assert_eq!(rev.finish().to_bits(), ref_bits);
    }

    // Exact cancellation to subnormal survivor 2^-1074.
    let sub_bits = acc_sum(&[1.0e308, f64::from_bits(1), -1.0e308]).to_bits();
    assert_eq!(sub_bits, 1);

    // Signed zero and IEEE round-to-nearest-even ties.
    assert_eq!(acc_sum(&[-0.0, -0.0]).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(acc_sum(&[-0.0, 0.0]).to_bits(), 0.0_f64.to_bits());
    assert_eq!(acc_sum(&[1.0, 0.5 * f64::EPSILON]), 1.0); // tie to even
    assert_eq!(
        acc_sum(&[1.0, f64::EPSILON, 0.5 * f64::EPSILON]),
        1.0 + 2.0 * f64::EPSILON
    ); // tie to even rounds up
    assert_eq!(
        acc_sum(&[1.0, 0.5 * f64::EPSILON, f64::from_bits(1)]),
        1.0 + f64::EPSILON
    ); // sticky bit breaks tie upward

    // f32 exact rounding without double rounding.
    assert_eq!(acc_sum_f32(&[1.0e20_f32, 1.0, -1.0e20, 2.5]), 3.5_f32);
}

#[test]
fn ozaki_i_i8_bf16_f16_exact_roundtrip_and_zero_alloc() {
    let n = 64usize;
    let src: Vec<f64> = (0..n)
        .map(|i| {
            let x = ((i as f64) * 0.314_159_265_358_979_3 - 9.7).sin() * 13.7;
            if i == 5 { 0.0 } else { x }
        })
        .collect();

    // 1. Ozaki-I i8: 8 slices × 7 bits = 55 > 53 bits -> exact 0-error reconstruction.
    let mut i8_bufs = vec![vec![0_i8; n]; 8];
    let mut i8_mut: Vec<&mut [i8]> = i8_bufs.iter_mut().map(Vec::as_mut_slice).collect();
    let mut rec_i8 = vec![0.0_f64; n];

    let meta_i8 = assert_zero_alloc(|| ozaki_split_i8_into(&src, &mut i8_mut, 7).unwrap());
    let i8_ref: Vec<&[i8]> = i8_bufs.iter().map(Vec::as_slice).collect();
    assert_zero_alloc(|| ozaki_reconstruct_i8_into(&i8_ref, meta_i8, &mut rec_i8).unwrap());

    for (i, (&orig, &rec)) in src.iter().zip(&rec_i8).enumerate() {
        assert!(
            (orig - rec).abs() <= 2.0 * f64::EPSILON * orig.abs().max(1.0),
            "ozaki i8 mismatch at {i}: orig={orig:e} rec={rec:e}"
        );
    }

    // 2. Ozaki-I bf16: 8 slices -> exact reconstruction.
    let mut bf16_bufs = vec![vec![0_u16; n]; 8];
    let mut bf16_mut: Vec<&mut [u16]> = bf16_bufs.iter_mut().map(Vec::as_mut_slice).collect();
    let mut rec_bf16 = vec![0.0_f64; n];

    let meta_bf16 = assert_zero_alloc(|| ozaki_split_bf16_into(&src, &mut bf16_mut).unwrap());
    let bf16_ref: Vec<&[u16]> = bf16_bufs.iter().map(Vec::as_slice).collect();
    assert_zero_alloc(|| ozaki_reconstruct_bf16_into(&bf16_ref, meta_bf16, &mut rec_bf16).unwrap());

    for (i, (&orig, &rec)) in src.iter().zip(&rec_bf16).enumerate() {
        assert!(
            (orig - rec).abs() <= 2.0 * f64::EPSILON * orig.abs().max(1.0),
            "ozaki bf16 mismatch at {i}: orig={orig:e} rec={rec:e}"
        );
    }

    // 3. Ozaki-I f16: 6 slices -> exact reconstruction.
    let mut f16_bufs = vec![vec![0_u16; n]; 6];
    let mut f16_mut: Vec<&mut [u16]> = f16_bufs.iter_mut().map(Vec::as_mut_slice).collect();
    let mut rec_f16 = vec![0.0_f64; n];

    let meta_f16 = assert_zero_alloc(|| ozaki_split_f16_into(&src, &mut f16_mut).unwrap());
    let f16_ref: Vec<&[u16]> = f16_bufs.iter().map(Vec::as_slice).collect();
    assert_zero_alloc(|| ozaki_reconstruct_f16_into(&f16_ref, meta_f16, &mut rec_f16).unwrap());

    for (i, (&orig, &rec)) in src.iter().zip(&rec_f16).enumerate() {
        assert!(
            (orig - rec).abs() <= 2.0 * f64::EPSILON * orig.abs().max(1.0),
            "ozaki f16 mismatch at {i}: orig={orig:e} rec={rec:e}"
        );
    }
}

#[test]
fn ozaki_ii_crt_emulates_exact_f64_dot_via_int8_modular_products() {
    let k_len = 32usize;
    let a: Vec<f64> = (0..k_len)
        .map(|i| ((i as f64) * 0.73 + 0.1).sin() * 7.5)
        .collect();
    let b: Vec<f64> = (0..k_len)
        .map(|i| ((i as f64) * 1.19 - 0.4).cos() * 4.25)
        .collect();

    let exact_dot = acc_dot(&a, &b).unwrap();

    // Test both exact u128 CRT (15 moduli) and DoubleDouble CRT (18 moduli).
    for num_moduli in [15usize, 18] {
        let plan = OzakiCrtPlan::new(num_moduli).unwrap();
        let mut a_slices = vec![vec![0_i8; k_len]; num_moduli];
        let mut b_slices = vec![vec![0_i8; k_len]; num_moduli];

        let mut a_mut: Vec<&mut [i8]> = a_slices.iter_mut().map(Vec::as_mut_slice).collect();
        let mut b_mut: Vec<&mut [i8]> = b_slices.iter_mut().map(Vec::as_mut_slice).collect();

        let meta_a = assert_zero_alloc(|| plan.split_i8_into(&a, &mut a_mut, 52).unwrap());
        let meta_b = assert_zero_alloc(|| plan.split_i8_into(&b, &mut b_mut, 52).unwrap());

        // Simulate INT8 GEMM/dot unit per prime modulus in i32.
        let mut c_mod = vec![0_i32; num_moduli];

        for s in 0..num_moduli {
            let mut acc = 0_i32;

            for i in 0..k_len {
                acc += i32::from(a_slices[s][i]) * i32::from(b_slices[s][i]);
            }

            c_mod[s] = acc;
        }

        let got = assert_zero_alloc(|| {
            plan.reconstruct_scalar_i32(&c_mod, meta_a.shift_exp + meta_b.shift_exp)
        });

        let rel_err = (got - exact_dot).abs() / exact_dot.abs().max(1.0);
        assert!(
            rel_err < 1e-14,
            "Ozaki-II CRT ({num_moduli} moduli) dot mismatch: got={got:e} exact={exact_dot:e} rel={rel_err:e}"
        );
    }
}

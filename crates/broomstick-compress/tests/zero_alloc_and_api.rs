//! Integration tests for `broomstick-compress`:
//! - `ZfpBlockCodec::decoded_len` across 1D–4D `f64`/`f32` streams & error paths
//! - `LosslessFloatCodec::decoded_len` across 1D & 2D `f64`/`f32` streams & error paths
//! - Symmetric 2D `f32` lossless Lorenzo API (`compress_2d_f32_into`, `decompress_2d_f32_into`,
//!   `compress_2d_f32`, `decompress_2d_f32`) with exact bit-for-bit IEEE-754 round-trips
//! - Counting-allocator `alloc_count == 0` verification on warm `*_into` & `decoded_len` paths

#![cfg(feature = "std")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use broomstick_compress::{CompressError, CompressWorkspace, LosslessFloatCodec, ZfpBlockCodec};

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

// SAFETY: Delegates directly to `std::alloc::System` while incrementing a thread-local counter.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY: Preconditions forwarded from `GlobalAlloc::alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY: Preconditions forwarded from `GlobalAlloc::alloc_zeroed`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        // SAFETY: Preconditions forwarded from `GlobalAlloc::realloc`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Preconditions forwarded from `GlobalAlloc::dealloc`.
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
        "`{label}` performed {count} unexpected heap allocation(s)"
    );

    out
}

#[test]
fn zfp_decoded_len_supports_1d_through_4d_and_rejects_bad_headers() {
    let mut ws = CompressWorkspace::new();
    let codec = ZfpBlockCodec::with_abs_error(1e-4).unwrap();

    // 1D f64 & f32 (including empty stream).
    let d1 = vec![1.0_f64; 37];
    let c1 = codec.compress_f64(&d1).unwrap();
    assert_eq!(ZfpBlockCodec::decoded_len(&c1).unwrap(), 37);

    let c1_empty = codec.compress_f64(&[]).unwrap();
    assert_eq!(ZfpBlockCodec::decoded_len(&c1_empty).unwrap(), 0);

    let d1_f32 = vec![0.5_f32; 53];
    let c1_f32 = codec.compress_f32(&d1_f32).unwrap();
    assert_eq!(ZfpBlockCodec::decoded_len(&c1_f32).unwrap(), 53);

    // 2D f64 & f32.
    let d2 = vec![0.25_f64; 11 * 13];
    let mut b2 = vec![0_u8; ZfpBlockCodec::max_compressed_len_2d_f64(11, 13)];
    let w2 = codec
        .compress_2d_f64_into(&d2, 11, 13, &mut b2, &mut ws)
        .unwrap();
    assert_eq!(ZfpBlockCodec::decoded_len(&b2[..w2]).unwrap(), 11 * 13);

    let d2_f32 = vec![0.25_f32; 9 * 17];
    let mut b2_f32 = vec![0_u8; ZfpBlockCodec::max_compressed_len_2d_f32(9, 17)];
    let w2_f32 = codec
        .compress_2d_f32_into(&d2_f32, 9, 17, &mut b2_f32, &mut ws)
        .unwrap();
    assert_eq!(
        ZfpBlockCodec::decoded_len(&b2_f32[..w2_f32]).unwrap(),
        9 * 17
    );

    // 3D f64.
    let d3 = vec![0.1_f64; 5 * 6 * 7];
    let mut b3 = vec![0_u8; ZfpBlockCodec::max_compressed_len_3d_f64(5, 6, 7)];
    let w3 = codec
        .compress_3d_f64_into(&d3, 5, 6, 7, &mut b3, &mut ws)
        .unwrap();
    assert_eq!(ZfpBlockCodec::decoded_len(&b3[..w3]).unwrap(), 5 * 6 * 7);

    // 4D f32.
    let d4 = vec![0.2_f32; 3 * 4 * 5 * 2];
    let mut b4 = vec![0_u8; ZfpBlockCodec::max_compressed_len_4d_f32(3, 4, 5, 2)];
    let w4 = codec
        .compress_4d_f32_into(&d4, 3, 4, 5, 2, &mut b4, &mut ws)
        .unwrap();
    assert_eq!(
        ZfpBlockCodec::decoded_len(&b4[..w4]).unwrap(),
        3 * 4 * 5 * 2
    );

    // Error cases.
    assert_eq!(
        ZfpBlockCodec::decoded_len(&c1[..10]),
        Err(CompressError::TruncatedInput)
    );

    let mut bad_magic = c1.clone();
    bad_magic[0] ^= 0xFF;
    assert_eq!(
        ZfpBlockCodec::decoded_len(&bad_magic),
        Err(CompressError::InvalidHeader)
    );

    let mut bad_ver = c1.clone();
    bad_ver[4] = 99;
    assert_eq!(
        ZfpBlockCodec::decoded_len(&bad_ver),
        Err(CompressError::UnsupportedVersion(99))
    );
}

#[test]
fn lossless_2d_f32_roundtrip_decoded_len_and_zero_alloc() {
    let codec = LosslessFloatCodec::new();
    let mut ws = CompressWorkspace::new();

    // 1. Smooth 2D f32 grid with special IEEE-754 values (NaN payloads, -0.0, subnormals, +-Inf).
    let (nx, ny) = (96, 80);
    let mut grid = Vec::with_capacity(nx * ny);

    for r in 0..nx {
        for c in 0..ny {
            grid.push(((r as f32) * 0.02).sin() * ((c as f32) * 0.02).cos() + 1.25);
        }
    }

    grid[0] = -0.0;
    grid[1] = 0.0;
    grid[2] = f32::from_bits(1);
    grid[3] = f32::from_bits(0x007F_FFFF);
    grid[17] = f32::from_bits(0x7FC0_ABCD);
    grid[18] = f32::from_bits(0xFFC0_4321);
    grid[19] = f32::from_bits(0x7F80_0001); // signaling NaN bit pattern
    grid[33] = f32::INFINITY;
    grid[34] = f32::NEG_INFINITY;

    // Alloc convenience API: compress_2d_f32 / decompress_2d_f32 + decoded_len.
    let compressed = codec.compress_2d_f32(&grid, nx, ny).unwrap();
    assert_eq!(
        LosslessFloatCodec::decoded_len(&compressed).unwrap(),
        nx * ny
    );

    let (decoded_vec, dnx, dny) = LosslessFloatCodec::decompress_2d_f32(&compressed).unwrap();
    assert_eq!((dnx, dny), (nx, ny));

    for (i, (&orig, &back)) in grid.iter().zip(decoded_vec.iter()).enumerate() {
        assert_eq!(
            orig.to_bits(),
            back.to_bits(),
            "2D f32 alloc mismatch at {i}"
        );
    }

    let ratio = ((nx * ny * 4) as f64) / (compressed.len() as f64);
    assert!(
        ratio >= 1.8,
        "expected >= 1.8x lossless 2D f32 Lorenzo ratio, got {ratio:.2}x"
    );

    // 2. Non-multiple-of-16 and degenerate 2D shapes.
    for &(rx, ry) in &[(0, 0), (0, 5), (1, 1), (3, 3), (17, 19)] {
        let mut src = Vec::with_capacity(rx * ry);

        for i in 0..(rx * ry) {
            src.push(match i % 7 {
                0 => -0.0_f32,
                1 => f32::from_bits(0x7FC0_0001 + (i as u32)),
                _ => ((i as f32) * 0.13).cos(),
            });
        }

        let bytes = codec.compress_2d_f32(&src, rx, ry).unwrap();
        assert_eq!(LosslessFloatCodec::decoded_len(&bytes).unwrap(), rx * ry);
        let (back, bx, by) = LosslessFloatCodec::decompress_2d_f32(&bytes).unwrap();
        assert_eq!((bx, by), (rx, ry));

        for (i, (&a, &b)) in src.iter().zip(back.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "shape ({rx},{ry}) idx {i}");
        }
    }

    // 3. LosslessFloatCodec::decoded_len on 1D f64, 1D f32, 2D f64, and bad headers.
    let c1_64 = codec.compress_f64(&[1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
    assert_eq!(LosslessFloatCodec::decoded_len(&c1_64).unwrap(), 5);

    let c1_32 = codec.compress_f32(&[1.0_f32, 2.0, 3.0]).unwrap();
    assert_eq!(LosslessFloatCodec::decoded_len(&c1_32).unwrap(), 3);

    let d2_64 = vec![1.0_f64; 13 * 7];
    let mut b2_64 = vec![0_u8; LosslessFloatCodec::max_compressed_len_2d_f64(13, 7)];
    let w2_64 = codec
        .compress_2d_f64_into(&d2_64, 13, 7, &mut b2_64, &mut ws)
        .unwrap();
    assert_eq!(
        LosslessFloatCodec::decoded_len(&b2_64[..w2_64]).unwrap(),
        13 * 7
    );

    // Truncated 2D header (between 16 and 24 bytes) must fail with TruncatedInput.
    assert_eq!(
        LosslessFloatCodec::decoded_len(&compressed[..20]),
        Err(CompressError::TruncatedInput)
    );
    assert_eq!(
        LosslessFloatCodec::decoded_len(&c1_64[..8]),
        Err(CompressError::TruncatedInput)
    );

    let mut bad_hdr = compressed.clone();
    bad_hdr[6] = 3;
    assert_eq!(
        LosslessFloatCodec::decoded_len(&bad_hdr),
        Err(CompressError::InvalidHeader)
    );

    // Cross-dtype rejection: decompress_2d_f32 must reject a 2D f64 stream.
    assert_eq!(
        LosslessFloatCodec::decompress_2d_f32(&b2_64[..w2_64]),
        Err(CompressError::InvalidHeader)
    );

    // 4. Strictly zero heap allocations on warm `*_into` and `decoded_len` loops.
    let mut dst_bytes = vec![0_u8; LosslessFloatCodec::max_compressed_len_2d_f32(nx, ny)];
    let mut dst_grid = vec![0.0_f32; nx * ny];
    let zfp = ZfpBlockCodec::with_abs_error(1e-4).unwrap();
    let mut zfp_bytes = vec![0_u8; ZfpBlockCodec::max_compressed_len_2d_f32(nx, ny)];
    let zfp_written = zfp
        .compress_2d_f32_into(&grid, nx, ny, &mut zfp_bytes, &mut ws)
        .unwrap();

    assert_zero_allocs(
        "LosslessFloatCodec 2D f32 compress/decompress_into + decoded_len",
        || {
            let written = codec
                .compress_2d_f32_into(&grid, nx, ny, &mut dst_bytes, &mut ws)
                .unwrap();
            let ll_len = LosslessFloatCodec::decoded_len(&dst_bytes[..written]).unwrap();
            let dims = LosslessFloatCodec::decompress_2d_f32_into(
                &dst_bytes[..written],
                &mut dst_grid,
                &mut ws,
            )
            .unwrap();
            let zfp_len = ZfpBlockCodec::decoded_len(&zfp_bytes[..zfp_written]).unwrap();
            black_box((written, ll_len, dims, zfp_len));
        },
    );

    for (i, (&orig, &back)) in grid.iter().zip(dst_grid.iter()).enumerate() {
        assert_eq!(
            orig.to_bits(),
            back.to_bits(),
            "zero-alloc 2D f32 mismatch at {i}"
        );
    }
}

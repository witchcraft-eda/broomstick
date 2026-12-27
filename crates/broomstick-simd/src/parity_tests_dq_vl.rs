//! Exhaustive bit-identity tests for `x86_64` AVX-512F+DQ+VL transforms, scans,
//! `k`-masked tails (`0..=131`), unaligned offsets (`0..=15`), and non-temporal
//! streaming stores (`_mm512_stream_pd` / `_mm512_stream_ps` + `_mm_sfence()`).

use std::format;
use std::vec;
use std::vec::Vec;

use super::{avx512, elem, fma_into, portable, scale_into};

fn assert_f64_bits_or_nan(got: f64, expected: f64, ctx: &str) {
    if expected.is_nan() {
        assert!(got.is_nan(), "{ctx}: expected NaN, got {got:?}");
    } else {
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "{ctx}: got={got:?} ({:#018x}) expected={expected:?} ({:#018x})",
            got.to_bits(),
            expected.to_bits()
        );
    }
}

fn assert_f32_bits_or_nan(got: f32, expected: f32, ctx: &str) {
    if expected.is_nan() {
        assert!(got.is_nan(), "{ctx}: expected NaN, got {got:?}");
    } else {
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "{ctx}: got={got:?} ({:#010x}) expected={expected:?} ({:#010x})",
            got.to_bits(),
            expected.to_bits()
        );
    }
}

fn assert_opt_pair_f64(got: Option<(f64, f64)>, expected: Option<(f64, f64)>, ctx: &str) {
    match (got, expected) {
        (None, None) => {}
        (Some((g0, g1)), Some((e0, e1))) => {
            assert_f64_bits_or_nan(g0, e0, &format!("{ctx} min"));
            assert_f64_bits_or_nan(g1, e1, &format!("{ctx} max"));
        }
        _ => panic!("{ctx}: Option mismatch got={got:?} expected={expected:?}"),
    }
}

fn assert_opt_pair_f32(got: Option<(f32, f32)>, expected: Option<(f32, f32)>, ctx: &str) {
    match (got, expected) {
        (None, None) => {}
        (Some((g0, g1)), Some((e0, e1))) => {
            assert_f32_bits_or_nan(g0, e0, &format!("{ctx} min"));
            assert_f32_bits_or_nan(g1, e1, &format!("{ctx} max"));
        }
        _ => panic!("{ctx}: Option mismatch got={got:?} expected={expected:?}"),
    }
}

fn assert_opt_f64(got: Option<f64>, expected: Option<f64>, ctx: &str) {
    match (got, expected) {
        (None, None) => {}
        (Some(g), Some(e)) => assert_f64_bits_or_nan(g, e, ctx),
        _ => panic!("{ctx}: Option mismatch got={got:?} expected={expected:?}"),
    }
}

fn assert_opt_f32(got: Option<f32>, expected: Option<f32>, ctx: &str) {
    match (got, expected) {
        (None, None) => {}
        (Some(g), Some(e)) => assert_f32_bits_or_nan(g, e, ctx),
        _ => panic!("{ctx}: Option mismatch got={got:?} expected={expected:?}"),
    }
}

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        let u = self.next_u64();
        let sign = if (u & 1) != 0 { -1.0 } else { 1.0 };
        let exp = ((u >> 1) % 40) as i32 - 20;
        let mant = ((u >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64));
        sign * (1.0 + mant) * 2.0_f64.powi(exp)
    }
}

fn check_dq_vl_f64(a: &[f64], b: &[f64], c: &[f64], dst_off: usize, label: &str) {
    let len = a.len();
    let mut dst_buf = vec![0.0_f64; len + dst_off];
    let mut port = vec![0.0_f64; len];

    for (scale, div) in [(1.8_f64, false), (0.0254, true), (-3.5, false)] {
        portable::linear_scale_f64(a, &mut port, scale, div);
        for stream in [false, true] {
            let out = &mut dst_buf[dst_off..dst_off + len];
            out.fill(-999.0);
            // SAFETY: Caller verified AVX-512F+DQ+VL+AVX2+FMA.
            unsafe {
                if stream {
                    avx512::dq_vl::linear_scale_f64_stream(a, out, scale, div);
                } else {
                    avx512::dq_vl::linear_scale_f64(a, out, scale, div);
                }
            }
            for i in 0..len {
                assert_f64_bits_or_nan(
                    out[i],
                    port[i],
                    &format!("{label} scale64 stream={stream} i={i}"),
                );
            }
        }
    }

    for (scale, offset, inv) in [
        (1.0, 273.15, false),
        (1.0, 273.15, true),
        (1.8, 32.0, false),
        (1.8, 32.0, true),
    ] {
        portable::affine_f64(a, &mut port, scale, offset, inv);
        for stream in [false, true] {
            let out = &mut dst_buf[dst_off..dst_off + len];
            out.fill(-999.0);
            // SAFETY: Caller verified AVX-512F+DQ+VL+AVX2+FMA.
            unsafe {
                if stream {
                    avx512::dq_vl::affine_f64_stream(a, out, scale, offset, inv);
                } else {
                    avx512::dq_vl::affine_f64(a, out, scale, offset, inv);
                }
            }
            for i in 0..len {
                assert_f64_bits_or_nan(
                    out[i],
                    port[i],
                    &format!("{label} affine64 stream={stream} i={i}"),
                );
            }
        }
    }

    let mut y_port = b.to_vec();
    portable::axpy_f64(-2.75, a, &mut y_port);
    let mut ab_port = vec![0.0; len];
    portable::axpby_f64(1.375, a, -0.625, b, &mut ab_port);
    let mut fm_port = vec![0.0; len];
    portable::fma_f64(a, b, c, &mut fm_port);
    let mut abs_port = vec![0.0; len];
    portable::abs_f64(a, &mut abs_port);
    let mut cl_port = vec![0.0; len];
    portable::clamp_f64(a, &mut cl_port, -1.5, 2.5);

    for stream in [false, true] {
        let mut y_buf = vec![0.0_f64; len + dst_off];
        y_buf[dst_off..dst_off + len].copy_from_slice(b);
        let mut ab_buf = vec![-1.0_f64; len + dst_off];
        let mut fm_buf = vec![-1.0_f64; len + dst_off];
        let mut abs_buf = vec![-1.0_f64; len + dst_off];
        let mut cl_buf = vec![-1.0_f64; len + dst_off];

        let y = &mut y_buf[dst_off..dst_off + len];
        let ab = &mut ab_buf[dst_off..dst_off + len];
        let fm = &mut fm_buf[dst_off..dst_off + len];
        let abso = &mut abs_buf[dst_off..dst_off + len];
        let cl = &mut cl_buf[dst_off..dst_off + len];

        // SAFETY: Caller verified AVX-512F+DQ+VL+AVX2+FMA.
        unsafe {
            if stream {
                avx512::dq_vl::axpy_f64_stream(-2.75, a, y);
                avx512::dq_vl::axpby_f64_stream(1.375, a, -0.625, b, ab);
                avx512::dq_vl::fma_f64_stream(a, b, c, fm);
                avx512::dq_vl::abs_f64_stream(a, abso);
                avx512::dq_vl::clamp_f64_stream(a, cl, -1.5, 2.5);
            } else {
                avx512::dq_vl::axpy_f64(-2.75, a, y);
                avx512::dq_vl::axpby_f64(1.375, a, -0.625, b, ab);
                avx512::dq_vl::fma_f64(a, b, c, fm);
                avx512::dq_vl::abs_f64(a, abso);
                avx512::dq_vl::clamp_f64(a, cl, -1.5, 2.5);
            }
        }

        for i in 0..len {
            assert_f64_bits_or_nan(y[i], y_port[i], &format!("{label} axpy64 s={stream} i={i}"));
            assert_f64_bits_or_nan(
                ab[i],
                ab_port[i],
                &format!("{label} axpby64 s={stream} i={i}"),
            );
            assert_f64_bits_or_nan(
                fm[i],
                fm_port[i],
                &format!("{label} fma64 s={stream} i={i}"),
            );
            assert_eq!(
                abso[i].to_bits(),
                abs_port[i].to_bits(),
                "{label} abs64 s={stream} i={i}"
            );
            assert_eq!(
                cl[i].to_bits(),
                cl_port[i].to_bits(),
                "{label} clamp64 s={stream} i={i}"
            );
        }
    }

    // SAFETY: Caller verified AVX-512F+DQ+VL+AVX2+FMA.
    unsafe {
        assert_eq!(
            avx512::dq_vl::all_finite_f64(a),
            portable::all_finite_f64(a),
            "{label} all_finite64"
        );
        assert_opt_pair_f64(
            avx512::dq_vl::min_max_f64(a),
            portable::min_max_f64(a),
            &format!("{label} min_max64"),
        );
        assert_opt_f64(
            avx512::dq_vl::max_abs_f64(a),
            portable::max_abs_f64(a),
            &format!("{label} max_abs64"),
        );
    }
}

fn check_dq_vl_f32(a: &[f32], b: &[f32], c: &[f32], dst_off: usize, label: &str) {
    let len = a.len();
    let mut dst_buf = vec![0.0_f32; len + dst_off];
    let mut port = vec![0.0_f32; len];

    for (scale, div) in [(1.8_f64, false), (0.0254, true), (-3.5, false)] {
        portable::linear_scale_f32(a, &mut port, scale, div);
        for stream in [false, true] {
            let out = &mut dst_buf[dst_off..dst_off + len];
            out.fill(-999.0);
            // SAFETY: Caller verified AVX-512F+DQ+VL+AVX2+FMA.
            unsafe {
                if stream {
                    avx512::dq_vl::linear_scale_f32_stream(a, out, scale, div);
                } else {
                    avx512::dq_vl::linear_scale_f32(a, out, scale, div);
                }
            }
            for i in 0..len {
                assert_f32_bits_or_nan(
                    out[i],
                    port[i],
                    &format!("{label} scale32 stream={stream} i={i}"),
                );
            }
        }
    }

    for (scale, offset, inv) in [
        (1.0, 273.15, false),
        (1.0, 273.15, true),
        (1.8, 32.0, false),
        (1.8, 32.0, true),
    ] {
        portable::affine_f32(a, &mut port, scale, offset, inv);
        for stream in [false, true] {
            let out = &mut dst_buf[dst_off..dst_off + len];
            out.fill(-999.0);
            // SAFETY: Caller verified AVX-512F+DQ+VL+AVX2+FMA.
            unsafe {
                if stream {
                    avx512::dq_vl::affine_f32_stream(a, out, scale, offset, inv);
                } else {
                    avx512::dq_vl::affine_f32(a, out, scale, offset, inv);
                }
            }
            for i in 0..len {
                assert_f32_bits_or_nan(
                    out[i],
                    port[i],
                    &format!("{label} affine32 stream={stream} i={i}"),
                );
            }
        }
    }

    let mut y_port = b.to_vec();
    portable::axpy_f32(-2.75, a, &mut y_port);
    let mut ab_port = vec![0.0; len];
    portable::axpby_f32(1.375, a, -0.625, b, &mut ab_port);
    let mut fm_port = vec![0.0; len];
    portable::fma_f32(a, b, c, &mut fm_port);
    let mut abs_port = vec![0.0; len];
    portable::abs_f32(a, &mut abs_port);
    let mut cl_port = vec![0.0; len];
    portable::clamp_f32(a, &mut cl_port, -1.5, 2.5);

    for stream in [false, true] {
        let mut y_buf = vec![0.0_f32; len + dst_off];
        y_buf[dst_off..dst_off + len].copy_from_slice(b);
        let mut ab_buf = vec![-1.0_f32; len + dst_off];
        let mut fm_buf = vec![-1.0_f32; len + dst_off];
        let mut abs_buf = vec![-1.0_f32; len + dst_off];
        let mut cl_buf = vec![-1.0_f32; len + dst_off];

        let y = &mut y_buf[dst_off..dst_off + len];
        let ab = &mut ab_buf[dst_off..dst_off + len];
        let fm = &mut fm_buf[dst_off..dst_off + len];
        let abso = &mut abs_buf[dst_off..dst_off + len];
        let cl = &mut cl_buf[dst_off..dst_off + len];

        // SAFETY: Caller verified AVX-512F+DQ+VL+AVX2+FMA.
        unsafe {
            if stream {
                avx512::dq_vl::axpy_f32_stream(-2.75, a, y);
                avx512::dq_vl::axpby_f32_stream(1.375, a, -0.625, b, ab);
                avx512::dq_vl::fma_f32_stream(a, b, c, fm);
                avx512::dq_vl::abs_f32_stream(a, abso);
                avx512::dq_vl::clamp_f32_stream(a, cl, -1.5, 2.5);
            } else {
                avx512::dq_vl::axpy_f32(-2.75, a, y);
                avx512::dq_vl::axpby_f32(1.375, a, -0.625, b, ab);
                avx512::dq_vl::fma_f32(a, b, c, fm);
                avx512::dq_vl::abs_f32(a, abso);
                avx512::dq_vl::clamp_f32(a, cl, -1.5, 2.5);
            }
        }

        for i in 0..len {
            assert_f32_bits_or_nan(y[i], y_port[i], &format!("{label} axpy32 s={stream} i={i}"));
            assert_f32_bits_or_nan(
                ab[i],
                ab_port[i],
                &format!("{label} axpby32 s={stream} i={i}"),
            );
            assert_f32_bits_or_nan(
                fm[i],
                fm_port[i],
                &format!("{label} fma32 s={stream} i={i}"),
            );
            assert_eq!(
                abso[i].to_bits(),
                abs_port[i].to_bits(),
                "{label} abs32 s={stream} i={i}"
            );
            assert_eq!(
                cl[i].to_bits(),
                cl_port[i].to_bits(),
                "{label} clamp32 s={stream} i={i}"
            );
        }
    }

    // SAFETY: Caller verified AVX-512F+DQ+VL+AVX2+FMA.
    unsafe {
        assert_eq!(
            avx512::dq_vl::all_finite_f32(a),
            portable::all_finite_f32(a),
            "{label} all_finite32"
        );
        assert_opt_pair_f32(
            avx512::dq_vl::min_max_f32(a),
            portable::min_max_f32(a),
            &format!("{label} min_max32"),
        );
        assert_opt_f32(
            avx512::dq_vl::max_abs_f32(a),
            portable::max_abs_f32(a),
            &format!("{label} max_abs32"),
        );
    }
}

#[test]
fn avx512_dq_vl_cached_and_streaming_parity_lengths_0_to_131_and_offsets() {
    if !avx512::has_avx512_dq_vl() {
        return;
    }

    let mut rng = Rng(0x512D_0001_CAFE_BABEu64);
    let base_a64: Vec<f64> = (0..160).map(|_| rng.next_f64()).collect();
    let base_b64: Vec<f64> = (0..160).map(|_| rng.next_f64()).collect();
    let base_c64: Vec<f64> = (0..160).map(|_| rng.next_f64()).collect();
    let base_a32: Vec<f32> = base_a64.iter().map(|&x| x as f32).collect();
    let base_b32: Vec<f32> = base_b64.iter().map(|&x| x as f32).collect();
    let base_c32: Vec<f32> = base_c64.iter().map(|&x| x as f32).collect();

    for len in 0..=131 {
        let src_off = len % 16;
        let dst_off = (len * 3) % 16;
        check_dq_vl_f64(
            &base_a64[src_off..src_off + len],
            &base_b64[src_off..src_off + len],
            &base_c64[src_off..src_off + len],
            dst_off,
            &format!("dqvl64 len={len} soff={src_off} doff={dst_off}"),
        );
        check_dq_vl_f32(
            &base_a32[src_off..src_off + len],
            &base_b32[src_off..src_off + len],
            &base_c32[src_off..src_off + len],
            dst_off,
            &format!("dqvl32 len={len} soff={src_off} doff={dst_off}"),
        );
    }

    // Explicitly exercise every 64-byte alignment offset 0..=15 for head + streaming body + tail.
    for dst_off in 0..=15 {
        for len in [0, 1, 7, 8, 15, 16, 17, 31, 32, 73] {
            check_dq_vl_f64(
                &base_a64[1..1 + len],
                &base_b64[2..2 + len],
                &base_c64[3..3 + len],
                dst_off,
                &format!("align64 doff={dst_off} len={len}"),
            );
            check_dq_vl_f32(
                &base_a32[1..1 + len],
                &base_b32[2..2 + len],
                &base_c32[3..3 + len],
                dst_off,
                &format!("align32 doff={dst_off} len={len}"),
            );
        }
    }
}

#[test]
fn avx512_dq_vl_ieee_edge_cases_and_lane_sweeps() {
    if !avx512::has_avx512_dq_vl() {
        return;
    }

    let snan64 = f64::from_bits(0x7FF0_0000_0000_0001);
    let neg_snan64 = f64::from_bits(0xFFF0_0000_0000_0001);
    let snan32 = f32::from_bits(0x7F80_0001);
    let neg_snan32 = f32::from_bits(0xFF80_0001);

    for pos in 0..37 {
        for &val in &[
            f64::NAN,
            snan64,
            neg_snan64,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -0.0,
            0.0,
            f64::from_bits(1),
            -f64::MIN_POSITIVE,
        ] {
            let mut v = vec![0.0_f64; 37];
            v[pos] = val;
            let z = vec![0.5_f64; 37];
            check_dq_vl_f64(
                &v,
                &z,
                &z,
                pos % 8,
                &format!("edge64 pos={pos} bits={:#x}", val.to_bits()),
            );
        }
    }

    for pos in 0..69 {
        for &val in &[
            f32::NAN,
            snan32,
            neg_snan32,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0_f32,
            0.0_f32,
            f32::from_bits(1),
            -f32::MIN_POSITIVE,
        ] {
            let mut v = vec![0.0_f32; 69];
            v[pos] = val;
            let z = vec![0.5_f32; 69];
            check_dq_vl_f32(
                &v,
                &z,
                &z,
                pos % 16,
                &format!("edge32 pos={pos} bits={:#x}", val.to_bits()),
            );
        }
    }
}

#[test]
fn stream_threshold_and_end_to_end_large_buffer_streaming_parity() {
    let thresh = avx512::stream_threshold_bytes();
    assert!(
        (4 * 1024 * 1024..=256 * 1024 * 1024).contains(&thresh),
        "unexpected L3/2 streaming threshold: {thresh}"
    );
    assert_eq!(thresh % 64, 0);

    // Cross the real runtime `should_stream_bytes` threshold at an unaligned start offset (+3)
    // and odd length (+37), exercising head + multi-MiB NT store body + odd tail end-to-end.
    let n = thresh / core::mem::size_of::<f64>() + 37;
    let off = 3;
    let src_buf: Vec<f64> = (0..n + off)
        .map(|i| ((i % 257) as f64 - 128.0) * 0.05)
        .collect();
    let pos_buf: Vec<f64> = (0..n + off)
        .map(|i| 0.25 + ((i % 257) as f64) * 0.05)
        .collect();
    let mut dst_buf = vec![0.0_f64; n + off];
    let mut cos_buf = vec![0.0_f64; n + off + 5];

    let src = &src_buf[off..off + n];
    let pos = &pos_buf[off..off + n];
    let dst = &mut dst_buf[off..off + n];

    scale_into(src, dst, 1.75).unwrap();
    let check_indices = (0..256)
        .chain((n / 2 - 64)..(n / 2 + 64))
        .chain((n - 256)..n);
    for i in check_indices.clone() {
        assert_eq!(dst[i].to_bits(), (src[i] * 1.75).to_bits(), "scale i={i}");
    }

    fma_into(src, pos, src, dst).unwrap();
    for i in check_indices.clone() {
        assert_eq!(
            dst[i].to_bits(),
            src[i].mul_add(pos[i], src[i]).to_bits(),
            "fma i={i}"
        );
    }

    elem::sqrt_into(pos, dst).unwrap();
    for i in check_indices.clone() {
        assert_eq!(dst[i].to_bits(), pos[i].sqrt().to_bits(), "sqrt i={i}");
    }

    elem::exp_into(src, dst).unwrap();
    for i in check_indices.clone() {
        assert_eq!(
            dst[i].to_bits(),
            broomstick_core::math::exp_f64(src[i]).to_bits(),
            "exp i={i}"
        );
    }

    // Mismatched sin_dst (+3) vs cos_dst (+5) alignment across the real streaming threshold.
    let cos_dst = &mut cos_buf[5..5 + n];
    elem::sin_cos_into(src, dst, cos_dst).unwrap();
    for i in check_indices {
        let (es, ec) = broomstick_core::math::sin_cos_f64(src[i]);
        assert_eq!(dst[i].to_bits(), es.to_bits(), "sin i={i}");
        assert_eq!(cos_dst[i].to_bits(), ec.to_bits(), "cos i={i}");
    }
}

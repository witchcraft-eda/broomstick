//! Exhaustive bit-identity tests across ALL four `x86_64` `elem` backends:
//! `avx512_dq_vl` (cached + NT `*_stream`), `avx512f`, and `avx2` vs [`portable`].

use std::vec;
use std::vec::Vec;

use super::{
    avx2, avx512_dq_vl_f32, avx512_dq_vl_f64, avx512f_f32, avx512f_f64, has_avx2_fma, portable,
};
use crate::avx512::{has_avx512_dq_vl, has_avx512f};

fn assert_bits_eq_f64(got: &[f64], expected: &[f64], ctx: &str) {
    assert_eq!(got.len(), expected.len(), "{ctx} len");
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        if e.is_nan() {
            assert!(g.is_nan(), "{ctx} i={i}: expected NaN got {g:?}");
        } else {
            assert_eq!(
                g.to_bits(),
                e.to_bits(),
                "{ctx} i={i}: got={g:?} ({:#018x}) expected={e:?} ({:#018x})",
                g.to_bits(),
                e.to_bits()
            );
        }
    }
}

fn assert_bits_eq_f32(got: &[f32], expected: &[f32], ctx: &str) {
    assert_eq!(got.len(), expected.len(), "{ctx} len");
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        if e.is_nan() {
            assert!(g.is_nan(), "{ctx} i={i}: expected NaN got {g:?}");
        } else {
            assert_eq!(
                g.to_bits(),
                e.to_bits(),
                "{ctx} i={i}: got={g:?} ({:#010x}) expected={e:?} ({:#010x})",
                g.to_bits(),
                e.to_bits()
            );
        }
    }
}

fn check_elem_f64_slice(signed: &[f64], pos: &[f64], dst_off: usize, cos_off: usize, label: &str) {
    let n = signed.len();
    let mut port = vec![0.0_f64; n];
    let mut port_cos = vec![0.0_f64; n];
    let mut out_buf = vec![0.0_f64; n + dst_off];
    let mut cos_buf = vec![0.0_f64; n + cos_off];

    macro_rules! check_unary {
        ($fn:ident, $stream_fn:ident, $inp:expr) => {
            portable::$fn($inp, &mut port);

            if has_avx512_dq_vl() {
                let out = &mut out_buf[dst_off..dst_off + n];
                out.fill(-777.0);
                // SAFETY: `has_avx512_dq_vl()` verified AVX-512F+DQ+VL+AVX2+FMA.
                unsafe { avx512_dq_vl_f64::$fn($inp, out) };
                assert_bits_eq_f64(out, &port, concat!(stringify!($fn), " dq_vl"));

                out.fill(-777.0);
                // SAFETY: `has_avx512_dq_vl()` verified AVX-512F+DQ+VL+AVX2+FMA.
                unsafe { avx512_dq_vl_f64::$stream_fn($inp, out) };
                assert_bits_eq_f64(out, &port, concat!(stringify!($fn), " dq_vl_stream"));
            }

            if has_avx512f() {
                let out = &mut out_buf[dst_off..dst_off + n];
                out.fill(-777.0);
                // SAFETY: `has_avx512f()` verified AVX-512F+AVX2+FMA.
                unsafe { avx512f_f64::$fn($inp, out) };
                assert_bits_eq_f64(out, &port, concat!(stringify!($fn), " avx512f"));
            }

            if has_avx2_fma() {
                let out = &mut out_buf[dst_off..dst_off + n];
                out.fill(-777.0);
                // SAFETY: `has_avx2_fma()` verified AVX2+FMA.
                unsafe { avx2::$fn($inp, out) };
                assert_bits_eq_f64(out, &port, concat!(stringify!($fn), " avx2"));
            }
        };
    }

    check_unary!(exp_f64, exp_f64_stream, signed);
    check_unary!(expm1_f64, expm1_f64_stream, signed);
    check_unary!(ln_f64, ln_f64_stream, pos);
    check_unary!(ln_1p_f64, ln_1p_f64_stream, pos);
    check_unary!(tanh_f64, tanh_f64_stream, signed);
    check_unary!(sqrt_f64, sqrt_f64_stream, pos);
    check_unary!(recip_sqrt_f64, recip_sqrt_f64_stream, pos);
    check_unary!(softplus_f64, softplus_f64_stream, signed);

    for x_max in [25.0_f64, -5.0, f64::NAN, f64::INFINITY] {
        portable::limexp_f64(pos, &mut port, x_max);
        if has_avx512_dq_vl() {
            let out = &mut out_buf[dst_off..dst_off + n];
            // SAFETY: `has_avx512_dq_vl()` verified AVX-512F+DQ+VL+AVX2+FMA.
            unsafe { avx512_dq_vl_f64::limexp_f64(pos, out, x_max) };
            assert_bits_eq_f64(out, &port, label);
            // SAFETY: `has_avx512_dq_vl()` verified AVX-512F+DQ+VL+AVX2+FMA.
            unsafe { avx512_dq_vl_f64::limexp_f64_stream(pos, out, x_max) };
            assert_bits_eq_f64(out, &port, label);
        }
        if has_avx512f() {
            let out = &mut out_buf[dst_off..dst_off + n];
            // SAFETY: `has_avx512f()` verified AVX-512F+AVX2+FMA.
            unsafe { avx512f_f64::limexp_f64(pos, out, x_max) };
            assert_bits_eq_f64(out, &port, label);
        }
        if has_avx2_fma() {
            let out = &mut out_buf[dst_off..dst_off + n];
            // SAFETY: `has_avx2_fma()` verified AVX2+FMA.
            unsafe { avx2::limexp_f64(pos, out, x_max) };
            assert_bits_eq_f64(out, &port, label);
        }
    }

    portable::sin_cos_f64(signed, &mut port, &mut port_cos);
    if has_avx512_dq_vl() {
        let out = &mut out_buf[dst_off..dst_off + n];
        let cos = &mut cos_buf[cos_off..cos_off + n];
        // SAFETY: `has_avx512_dq_vl()` verified AVX-512F+DQ+VL+AVX2+FMA.
        unsafe { avx512_dq_vl_f64::sin_cos_f64(signed, out, cos) };
        assert_bits_eq_f64(out, &port, label);
        assert_bits_eq_f64(cos, &port_cos, label);
        // SAFETY: `has_avx512_dq_vl()` verified AVX-512F+DQ+VL+AVX2+FMA.
        unsafe { avx512_dq_vl_f64::sin_cos_f64_stream(signed, out, cos) };
        assert_bits_eq_f64(out, &port, label);
        assert_bits_eq_f64(cos, &port_cos, label);
    }
    if has_avx512f() {
        let out = &mut out_buf[dst_off..dst_off + n];
        let cos = &mut cos_buf[cos_off..cos_off + n];
        // SAFETY: `has_avx512f()` verified AVX-512F+AVX2+FMA.
        unsafe { avx512f_f64::sin_cos_f64(signed, out, cos) };
        assert_bits_eq_f64(out, &port, label);
        assert_bits_eq_f64(cos, &port_cos, label);
    }
    if has_avx2_fma() {
        let out = &mut out_buf[dst_off..dst_off + n];
        let cos = &mut cos_buf[cos_off..cos_off + n];
        // SAFETY: `has_avx2_fma()` verified AVX2+FMA.
        unsafe { avx2::sin_cos_f64(signed, out, cos) };
        assert_bits_eq_f64(out, &port, label);
        assert_bits_eq_f64(cos, &port_cos, label);
    }
}

fn check_elem_f32_slice(signed: &[f32], pos: &[f32], dst_off: usize, cos_off: usize, label: &str) {
    let n = signed.len();
    let mut port = vec![0.0_f32; n];
    let mut port_cos = vec![0.0_f32; n];
    let mut out_buf = vec![0.0_f32; n + dst_off];
    let mut cos_buf = vec![0.0_f32; n + cos_off];

    macro_rules! check_unary {
        ($fn:ident, $stream_fn:ident, $inp:expr) => {
            portable::$fn($inp, &mut port);

            if has_avx512_dq_vl() {
                let out = &mut out_buf[dst_off..dst_off + n];
                out.fill(-777.0);
                // SAFETY: `has_avx512_dq_vl()` verified AVX-512F+DQ+VL+AVX2+FMA.
                unsafe { avx512_dq_vl_f32::$fn($inp, out) };
                assert_bits_eq_f32(out, &port, concat!(stringify!($fn), " dq_vl"));

                out.fill(-777.0);
                // SAFETY: `has_avx512_dq_vl()` verified AVX-512F+DQ+VL+AVX2+FMA.
                unsafe { avx512_dq_vl_f32::$stream_fn($inp, out) };
                assert_bits_eq_f32(out, &port, concat!(stringify!($fn), " dq_vl_stream"));
            }

            if has_avx512f() {
                let out = &mut out_buf[dst_off..dst_off + n];
                out.fill(-777.0);
                // SAFETY: `has_avx512f()` verified AVX-512F+AVX2+FMA.
                unsafe { avx512f_f32::$fn($inp, out) };
                assert_bits_eq_f32(out, &port, concat!(stringify!($fn), " avx512f"));
            }

            if has_avx2_fma() {
                let out = &mut out_buf[dst_off..dst_off + n];
                out.fill(-777.0);
                // SAFETY: `has_avx2_fma()` verified AVX2+FMA.
                unsafe { avx2::$fn($inp, out) };
                assert_bits_eq_f32(out, &port, concat!(stringify!($fn), " avx2"));
            }
        };
    }

    check_unary!(exp_f32, exp_f32_stream, signed);
    check_unary!(expm1_f32, expm1_f32_stream, signed);
    check_unary!(ln_f32, ln_f32_stream, pos);
    check_unary!(ln_1p_f32, ln_1p_f32_stream, pos);
    check_unary!(tanh_f32, tanh_f32_stream, signed);
    check_unary!(sqrt_f32, sqrt_f32_stream, pos);
    check_unary!(recip_sqrt_f32, recip_sqrt_f32_stream, pos);
    check_unary!(softplus_f32, softplus_f32_stream, signed);

    for x_max in [25.0_f32, -5.0, f32::NAN, f32::INFINITY] {
        portable::limexp_f32(pos, &mut port, x_max);
        if has_avx512_dq_vl() {
            let out = &mut out_buf[dst_off..dst_off + n];
            // SAFETY: `has_avx512_dq_vl()` verified AVX-512F+DQ+VL+AVX2+FMA.
            unsafe { avx512_dq_vl_f32::limexp_f32(pos, out, x_max) };
            assert_bits_eq_f32(out, &port, label);
            // SAFETY: `has_avx512_dq_vl()` verified AVX-512F+DQ+VL+AVX2+FMA.
            unsafe { avx512_dq_vl_f32::limexp_f32_stream(pos, out, x_max) };
            assert_bits_eq_f32(out, &port, label);
        }
        if has_avx512f() {
            let out = &mut out_buf[dst_off..dst_off + n];
            // SAFETY: `has_avx512f()` verified AVX-512F+AVX2+FMA.
            unsafe { avx512f_f32::limexp_f32(pos, out, x_max) };
            assert_bits_eq_f32(out, &port, label);
        }
        if has_avx2_fma() {
            let out = &mut out_buf[dst_off..dst_off + n];
            // SAFETY: `has_avx2_fma()` verified AVX2+FMA.
            unsafe { avx2::limexp_f32(pos, out, x_max) };
            assert_bits_eq_f32(out, &port, label);
        }
    }

    portable::sin_cos_f32(signed, &mut port, &mut port_cos);
    if has_avx512_dq_vl() {
        let out = &mut out_buf[dst_off..dst_off + n];
        let cos = &mut cos_buf[cos_off..cos_off + n];
        // SAFETY: `has_avx512_dq_vl()` verified AVX-512F+DQ+VL+AVX2+FMA.
        unsafe { avx512_dq_vl_f32::sin_cos_f32(signed, out, cos) };
        assert_bits_eq_f32(out, &port, label);
        assert_bits_eq_f32(cos, &port_cos, label);
        // SAFETY: `has_avx512_dq_vl()` verified AVX-512F+DQ+VL+AVX2+FMA.
        unsafe { avx512_dq_vl_f32::sin_cos_f32_stream(signed, out, cos) };
        assert_bits_eq_f32(out, &port, label);
        assert_bits_eq_f32(cos, &port_cos, label);
    }
    if has_avx512f() {
        let out = &mut out_buf[dst_off..dst_off + n];
        let cos = &mut cos_buf[cos_off..cos_off + n];
        // SAFETY: `has_avx512f()` verified AVX-512F+AVX2+FMA.
        unsafe { avx512f_f32::sin_cos_f32(signed, out, cos) };
        assert_bits_eq_f32(out, &port, label);
        assert_bits_eq_f32(cos, &port_cos, label);
    }
    if has_avx2_fma() {
        let out = &mut out_buf[dst_off..dst_off + n];
        let cos = &mut cos_buf[cos_off..cos_off + n];
        // SAFETY: `has_avx2_fma()` verified AVX2+FMA.
        unsafe { avx2::sin_cos_f32(signed, out, cos) };
        assert_bits_eq_f32(out, &port, label);
        assert_bits_eq_f32(cos, &port_cos, label);
    }
}

#[test]
fn all_x86_64_elem_backends_bit_exact_lengths_0_to_131_and_streaming() {
    for len in 0..=131 {
        let signed64: Vec<f64> = (0..len)
            .map(|i| {
                let v = (i as f64 - 64.0) * 0.37;
                if i == 7 { -0.0 } else { v }
            })
            .collect();
        let pos64: Vec<f64> = (0..len)
            .map(|i| 0.05 + (i as f64) * 0.63 + ((i % 5) as f64) * 0.01)
            .collect();
        let dst_off = len % 16;
        // Alternate matching (`cos_off == dst_off`) and mismatched (`cos_off != dst_off`)
        // to cover both `<true, true>` and `<true, false>` streaming loops in `sin_cos`.
        let cos_off = if len % 2 == 0 {
            dst_off
        } else {
            (dst_off + 3) % 16
        };
        check_elem_f64_slice(&signed64, &pos64, dst_off, cos_off, "elem64");

        let signed32: Vec<f32> = signed64.iter().map(|&x| x as f32).collect();
        let pos32: Vec<f32> = pos64.iter().map(|&x| x as f32).collect();
        check_elem_f32_slice(&signed32, &pos32, dst_off, cos_off, "elem32");
    }
}

#[test]
fn all_x86_64_elem_backends_bit_exact_edge_cases_and_alignments() {
    let edges64 = [
        0.0_f64,
        -0.0,
        1e-16,
        -1e-16,
        0.25,
        -0.25,
        0.55,
        -0.55,
        0.6,
        -0.6,
        1.0,
        -1.0,
        2.5,
        -2.5,
        20.0,
        -20.0,
        25.0,
        -25.0,
        100.0,
        -100.0,
        709.0,
        -740.0,
        1e7,
        -1e7,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        f64::from_bits(1),
        -f64::from_bits(1),
        f64::MAX,
        -f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::from_bits(0x7FF0_0000_0000_0001),
        f64::from_bits(0xFFF8_1234_5678_9ABC),
    ];

    // Repeat edges across 73 elements so 4-way cold fallbacks + masked tails both see every edge.
    let big64: Vec<f64> = (0..73).map(|i| edges64[i % edges64.len()]).collect();
    let big32: Vec<f32> = big64.iter().map(|&x| x as f32).collect();

    for off in 0..=15 {
        check_elem_f64_slice(&big64, &big64, off, (off + 5) % 16, "edges64");
        check_elem_f32_slice(&big32, &big32, off, (off + 5) % 16, "edges32");
    }

    // Small odd-length slices (1..=15) containing single edge values at lane 0 and last lane.
    for len in 1..=15 {
        for &edge in &[
            -0.0_f64,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(1),
            -1.0,
            710.0,
        ] {
            let mut v = vec![0.42_f64; len];
            v[len - 1] = edge;
            check_elem_f64_slice(&v, &v, len % 8, 0, "small_edge64");
            let v32: Vec<f32> = v.iter().map(|&x| x as f32).collect();
            check_elem_f32_slice(&v32, &v32, len % 16, 0, "small_edge32");
        }
    }
}

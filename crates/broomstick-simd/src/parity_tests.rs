use std::vec;
use std::vec::Vec;

use super::{backend, portable};

#[test]
fn simd_and_portable_kernels_are_bit_identical_across_lengths_and_edge_values() {
    let special_f64 = [
        0.0_f64,
        -0.0,
        1.0,
        -1.0,
        273.15,
        1e16,
        -1e16,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        f64::from_bits(1),
        -f64::from_bits(1),
        123.456_789_012_345,
    ];

    let linear_cases = [
        (1000.0, false),
        (1000.0, true),
        (0.0254, false),
        (0.0254, true),
    ];

    let affine_cases = [
        (1.0, 273.15, true),
        (1.0, 273.15, false),
        (1e-3, 273.15, true),
        (1e-3, 273.15, false),
    ];

    for len in 0..=37 {
        let src64: Vec<f64> = (0..len)
            .map(|i| special_f64[i % special_f64.len()] + (i as f64) * 0.125)
            .collect();
        let rhs64: Vec<f64> = (0..len).map(|i| ((i as f64) * 1.75 - 11.0) * 0.3).collect();
        let add64: Vec<f64> = (0..len).map(|i| -((i as f64) * 0.5 - 3.25)).collect();

        for (scale, div) in linear_cases {
            let mut out_simd = vec![0.0_f64; len];
            let mut out_port = vec![0.0_f64; len];

            backend::linear_scale_f64(&src64, &mut out_simd, scale, div);
            portable::linear_scale_f64(&src64, &mut out_port, scale, div);

            for i in 0..len {
                assert_eq!(
                    out_simd[i].to_bits(),
                    out_port[i].to_bits(),
                    "len={len} i={i}"
                );
            }
        }

        for (scale, offset, inv) in affine_cases {
            let mut out_simd = vec![0.0_f64; len];
            let mut out_port = vec![0.0_f64; len];

            backend::affine_f64(&src64, &mut out_simd, scale, offset, inv);
            portable::affine_f64(&src64, &mut out_port, scale, offset, inv);

            for i in 0..len {
                assert_eq!(
                    out_simd[i].to_bits(),
                    out_port[i].to_bits(),
                    "affine len={len} i={i}"
                );
            }
        }

        // axpy, axpby, fma, abs, clamp, prefix_sum (f64)
        let mut y_simd = rhs64.clone();
        let mut y_port = rhs64.clone();
        backend::axpy_f64(-2.75, &src64, &mut y_simd);
        portable::axpy_f64(-2.75, &src64, &mut y_port);

        let mut ab_simd = vec![0.0_f64; len];
        let mut ab_port = vec![0.0_f64; len];
        backend::axpby_f64(1.25, &src64, -0.75, &rhs64, &mut ab_simd);
        portable::axpby_f64(1.25, &src64, -0.75, &rhs64, &mut ab_port);

        let mut fma_simd = vec![0.0_f64; len];
        let mut fma_port = vec![0.0_f64; len];
        backend::fma_f64(&src64, &rhs64, &add64, &mut fma_simd);
        portable::fma_f64(&src64, &rhs64, &add64, &mut fma_port);

        let mut abs_simd = vec![0.0_f64; len];
        let mut abs_port = vec![0.0_f64; len];
        backend::abs_f64(&src64, &mut abs_simd);
        portable::abs_f64(&src64, &mut abs_port);

        let mut cl_simd = vec![0.0_f64; len];
        let mut cl_port = vec![0.0_f64; len];
        backend::clamp_f64(&src64, &mut cl_simd, -10.0, 100.0);
        portable::clamp_f64(&src64, &mut cl_port, -10.0, 100.0);

        let mut ps_simd = vec![0.0_f64; len];
        let mut ps_port = vec![0.0_f64; len];
        backend::prefix_sum_f64(&src64, &mut ps_simd);
        portable::prefix_sum_f64(&src64, &mut ps_port);

        for i in 0..len {
            assert_eq!(
                y_simd[i].to_bits(),
                y_port[i].to_bits(),
                "axpy len={len} i={i}"
            );
            assert_eq!(
                ab_simd[i].to_bits(),
                ab_port[i].to_bits(),
                "axpby len={len} i={i}"
            );
            assert_eq!(
                fma_simd[i].to_bits(),
                fma_port[i].to_bits(),
                "fma len={len} i={i}"
            );
            assert_eq!(
                abs_simd[i].to_bits(),
                abs_port[i].to_bits(),
                "abs len={len} i={i}"
            );
            assert_eq!(
                cl_simd[i].to_bits(),
                cl_port[i].to_bits(),
                "clamp len={len} i={i}"
            );
            assert_eq!(
                ps_simd[i].to_bits(),
                ps_port[i].to_bits(),
                "prefix_sum len={len} i={i}"
            );
        }

        assert_eq!(
            backend::all_finite_f64(&src64),
            portable::all_finite_f64(&src64)
        );
        assert_eq!(
            backend::min_max_f64(&src64).map(|(a, b)| (a.to_bits(), b.to_bits())),
            portable::min_max_f64(&src64).map(|(a, b)| (a.to_bits(), b.to_bits()))
        );
        assert_eq!(
            backend::max_abs_f64(&src64).map(f64::to_bits),
            portable::max_abs_f64(&src64).map(f64::to_bits)
        );
        assert_eq!(
            backend::sum_blocked_neumaier_f64(&src64).to_bits(),
            portable::sum_blocked_neumaier_f64(&src64).to_bits()
        );
        assert_eq!(
            backend::sum_abs_f64(&src64).to_bits(),
            portable::sum_abs_f64(&src64).to_bits()
        );
        assert_eq!(
            backend::dot_blocked_neumaier_f64(&src64, &rhs64).to_bits(),
            portable::dot_blocked_neumaier_f64(&src64, &rhs64).to_bits()
        );
        assert_eq!(
            backend::norm_l2_f64(&src64).to_bits(),
            portable::norm_l2_f64(&src64).to_bits()
        );

        let src32: Vec<f32> = src64.iter().map(|&x| x as f32).collect();
        let rhs32: Vec<f32> = rhs64.iter().map(|&x| x as f32).collect();
        let add32: Vec<f32> = add64.iter().map(|&x| x as f32).collect();

        for (scale, div) in linear_cases {
            let mut out_simd = vec![0.0_f32; len];
            let mut out_port = vec![0.0_f32; len];

            backend::linear_scale_f32(&src32, &mut out_simd, scale, div);
            portable::linear_scale_f32(&src32, &mut out_port, scale, div);

            for i in 0..len {
                assert_eq!(
                    out_simd[i].to_bits(),
                    out_port[i].to_bits(),
                    "f32 len={len} i={i}"
                );
            }
        }

        for (scale, offset, inv) in affine_cases {
            let mut out_simd = vec![0.0_f32; len];
            let mut out_port = vec![0.0_f32; len];

            backend::affine_f32(&src32, &mut out_simd, scale, offset, inv);
            portable::affine_f32(&src32, &mut out_port, scale, offset, inv);

            for i in 0..len {
                assert_eq!(
                    out_simd[i].to_bits(),
                    out_port[i].to_bits(),
                    "f32 affine len={len} i={i}"
                );
            }
        }

        let mut y32_simd = rhs32.clone();
        let mut y32_port = rhs32.clone();
        backend::axpy_f32(-2.75, &src32, &mut y32_simd);
        portable::axpy_f32(-2.75, &src32, &mut y32_port);

        let mut ab32_simd = vec![0.0_f32; len];
        let mut ab32_port = vec![0.0_f32; len];
        backend::axpby_f32(1.25, &src32, -0.75, &rhs32, &mut ab32_simd);
        portable::axpby_f32(1.25, &src32, -0.75, &rhs32, &mut ab32_port);

        let mut fma32_simd = vec![0.0_f32; len];
        let mut fma32_port = vec![0.0_f32; len];
        backend::fma_f32(&src32, &rhs32, &add32, &mut fma32_simd);
        portable::fma_f32(&src32, &rhs32, &add32, &mut fma32_port);

        let mut abs32_simd = vec![0.0_f32; len];
        let mut abs32_port = vec![0.0_f32; len];
        backend::abs_f32(&src32, &mut abs32_simd);
        portable::abs_f32(&src32, &mut abs32_port);

        let mut cl32_simd = vec![0.0_f32; len];
        let mut cl32_port = vec![0.0_f32; len];
        backend::clamp_f32(&src32, &mut cl32_simd, -10.0, 100.0);
        portable::clamp_f32(&src32, &mut cl32_port, -10.0, 100.0);

        let mut ps32_simd = vec![0.0_f32; len];
        let mut ps32_port = vec![0.0_f32; len];
        backend::prefix_sum_f32(&src32, &mut ps32_simd);
        portable::prefix_sum_f32(&src32, &mut ps32_port);

        for i in 0..len {
            assert_eq!(y32_simd[i].to_bits(), y32_port[i].to_bits());
            assert_eq!(ab32_simd[i].to_bits(), ab32_port[i].to_bits());
            assert_eq!(fma32_simd[i].to_bits(), fma32_port[i].to_bits());
            assert_eq!(abs32_simd[i].to_bits(), abs32_port[i].to_bits());
            assert_eq!(cl32_simd[i].to_bits(), cl32_port[i].to_bits());
            assert_eq!(ps32_simd[i].to_bits(), ps32_port[i].to_bits());
        }

        assert_eq!(
            backend::all_finite_f32(&src32),
            portable::all_finite_f32(&src32)
        );
        assert_eq!(
            backend::min_max_f32(&src32).map(|(a, b)| (a.to_bits(), b.to_bits())),
            portable::min_max_f32(&src32).map(|(a, b)| (a.to_bits(), b.to_bits()))
        );
        assert_eq!(
            backend::max_abs_f32(&src32).map(f32::to_bits),
            portable::max_abs_f32(&src32).map(f32::to_bits)
        );
        assert_eq!(
            backend::sum_blocked_neumaier_f32(&src32).to_bits(),
            portable::sum_blocked_neumaier_f32(&src32).to_bits()
        );
        assert_eq!(
            backend::sum_abs_f32(&src32).to_bits(),
            portable::sum_abs_f32(&src32).to_bits()
        );
        assert_eq!(
            backend::dot_blocked_neumaier_f32(&src32, &rhs32).to_bits(),
            portable::dot_blocked_neumaier_f32(&src32, &rhs32).to_bits()
        );
        assert_eq!(
            backend::norm_l2_f32(&src32).to_bits(),
            portable::norm_l2_f32(&src32).to_bits()
        );
    }

    // Non-finite, NaN-ignoring min_max/max_abs, all-NaN, extreme scaling, and signed-zero parity:
    let edge_cases: [&[f64]; 8] = [
        &[0.0, -0.0, 0.0, -0.0, 0.0],
        &[-0.0, 0.0],
        &[f64::NAN, 3.0, -2.0, f64::NAN, 7.0],
        &[f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN],
        &[1.0, f64::INFINITY, -3.0, 4.0, 5.0],
        &[1.0, f64::NEG_INFINITY, f64::NAN, 2.0, 9.0],
        &[3.0e300, -4.0e300, 1.0e299, -2.0e299, 5.0e300],
        &[
            3.0e-300,
            -4.0e-300,
            f64::from_bits(1),
            -f64::from_bits(3),
            5.0e-300,
        ],
    ];

    for case in edge_cases {
        assert_eq!(
            backend::all_finite_f64(case),
            portable::all_finite_f64(case)
        );

        let nm = backend::min_max_f64(case).unwrap();
        let pm = portable::min_max_f64(case).unwrap();

        if nm.0.is_nan() {
            assert!(pm.0.is_nan() && pm.1.is_nan() && nm.1.is_nan());
        } else {
            assert_eq!(nm.0.to_bits(), pm.0.to_bits(), "case={case:?}");
            assert_eq!(nm.1.to_bits(), pm.1.to_bits(), "case={case:?}");
        }

        let na = backend::max_abs_f64(case).unwrap();
        let pa = portable::max_abs_f64(case).unwrap();
        assert_eq!(na.is_nan(), pa.is_nan());
        if !na.is_nan() {
            assert_eq!(na.to_bits(), pa.to_bits(), "max_abs case={case:?}");
        }

        let ns = backend::sum_blocked_neumaier_f64(case);
        let ps = portable::sum_blocked_neumaier_f64(case);
        assert_eq!(ns.is_nan(), ps.is_nan());
        if !ns.is_nan() {
            assert_eq!(ns.to_bits(), ps.to_bits());
        }

        let nsa = backend::sum_abs_f64(case);
        let psa = portable::sum_abs_f64(case);
        assert_eq!(nsa.is_nan(), psa.is_nan());
        if !nsa.is_nan() {
            assert_eq!(nsa.to_bits(), psa.to_bits());
        }

        let nl2 = backend::norm_l2_f64(case);
        let pl2 = portable::norm_l2_f64(case);
        assert_eq!(nl2.is_nan(), pl2.is_nan());
        if !nl2.is_nan() {
            assert_eq!(nl2.to_bits(), pl2.to_bits(), "norm_l2 case={case:?}");
        }

        let mut cl_simd = vec![0.0_f64; case.len()];
        let mut cl_port = vec![0.0_f64; case.len()];
        backend::clamp_f64(case, &mut cl_simd, -1.0, 2.0);
        portable::clamp_f64(case, &mut cl_port, -1.0, 2.0);

        for i in 0..case.len() {
            assert_eq!(cl_simd[i].is_nan(), cl_port[i].is_nan());
            if !cl_simd[i].is_nan() {
                assert_eq!(cl_simd[i].to_bits(), cl_port[i].to_bits());
            }
        }
    }
}

macro_rules! scan_parity {
    ($test:ident, $float:ident, $min_max:ident, $max_abs:ident, $finite:ident, $signaling:expr) => {
        #[test]
        fn $test() {
            let special = [
                0.0,
                -0.0,
                $float::from_bits(1),
                -$float::MIN_POSITIVE,
                $float::MAX,
                $float::INFINITY,
                $float::NEG_INFINITY,
                $float::NAN,
                $float::from_bits($signaling),
                -$float::from_bits($signaling),
            ];

            // Exercise every lane, including a final partial vector. The
            // displaced lane holds the only occurrence of the extremum.
            for len in 5..=12 {
                for lane in 4..len {
                    for extremum in [0.0, 2.0] {
                        for value in special {
                            let mut values = [1.0; 12];
                            values[lane - 4] = extremum;
                            values[lane] = value;
                            let input = std::hint::black_box(&values[..len]);

                            assert_eq!(backend::$finite(input), portable::$finite(input));

                            let bits =
                                |(min, max): ($float, $float)| (min.to_bits(), max.to_bits());
                            assert_eq!(
                                backend::$min_max(input).map(bits),
                                portable::$min_max(input).map(bits),
                                "len={len}, lane={lane}, value={:#x}",
                                value.to_bits()
                            );

                            let a = backend::$max_abs(input).unwrap();
                            let b = portable::$max_abs(input).unwrap();
                            assert_eq!(a.is_nan(), b.is_nan());
                            if !a.is_nan() {
                                assert_eq!(
                                    a.to_bits(),
                                    b.to_bits(),
                                    "max_abs len={len}, lane={lane}, value={:#x}",
                                    value.to_bits()
                                );
                            }
                        }
                    }
                }
            }
        }
    };
}

scan_parity!(
    scans_f32,
    f32,
    min_max_f32,
    max_abs_f32,
    all_finite_f32,
    0x7f80_0001
);
scan_parity!(
    scans_f64,
    f64,
    min_max_f64,
    max_abs_f64,
    all_finite_f64,
    0x7ff0_0000_0000_0001
);

#[cfg(target_arch = "x86_64")]
mod x86_64_exhaustive {
    use std::format;
    use std::vec;
    use std::vec::Vec;

    use crate::{
        F32_HI_THRESH, F32_LO_THRESH, F64_HI_THRESH, F64_LO_THRESH, avx512, portable, x86_64,
    };

    fn assert_f64_bits_or_nan(got: f64, expected: f64, ctx: &str) {
        assert_eq!(
            got.is_nan(),
            expected.is_nan(),
            "{ctx}: NaN mismatch got={got:?} ({:#x}) expected={expected:?} ({:#x})",
            got.to_bits(),
            expected.to_bits()
        );
        if !got.is_nan() {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "{ctx}: got={got:?} ({:#x}) expected={expected:?} ({:#x})",
                got.to_bits(),
                expected.to_bits()
            );
        }
    }

    fn assert_f32_bits_or_nan(got: f32, expected: f32, ctx: &str) {
        assert_eq!(
            got.is_nan(),
            expected.is_nan(),
            "{ctx}: NaN mismatch got={got:?} ({:#x}) expected={expected:?} ({:#x})",
            got.to_bits(),
            expected.to_bits()
        );
        if !got.is_nan() {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "{ctx}: got={got:?} ({:#x}) expected={expected:?} ({:#x})",
                got.to_bits(),
                expected.to_bits()
            );
        }
    }

    fn assert_opt_pair_f64(got: Option<(f64, f64)>, expected: Option<(f64, f64)>, ctx: &str) {
        match (got, expected) {
            (None, None) => {}
            (Some((g0, g1)), Some((e0, e1))) => {
                assert_eq!(g0.to_bits(), e0.to_bits(), "{ctx}: min mismatch");
                assert_eq!(g1.to_bits(), e1.to_bits(), "{ctx}: max mismatch");
            }
            _ => panic!("{ctx}: Option mismatch got={got:?} expected={expected:?}"),
        }
    }

    fn assert_opt_pair_f32(got: Option<(f32, f32)>, expected: Option<(f32, f32)>, ctx: &str) {
        match (got, expected) {
            (None, None) => {}
            (Some((g0, g1)), Some((e0, e1))) => {
                assert_eq!(g0.to_bits(), e0.to_bits(), "{ctx}: min mismatch");
                assert_eq!(g1.to_bits(), e1.to_bits(), "{ctx}: max mismatch");
            }
            _ => panic!("{ctx}: Option mismatch got={got:?} expected={expected:?}"),
        }
    }

    fn assert_opt_f64(got: Option<f64>, expected: Option<f64>, ctx: &str) {
        match (got, expected) {
            (None, None) => {}
            (Some(g), Some(e)) => assert_eq!(g.to_bits(), e.to_bits(), "{ctx}"),
            _ => panic!("{ctx}: Option mismatch got={got:?} expected={expected:?}"),
        }
    }

    fn assert_opt_f32(got: Option<f32>, expected: Option<f32>, ctx: &str) {
        match (got, expected) {
            (None, None) => {}
            (Some(g), Some(e)) => assert_eq!(g.to_bits(), e.to_bits(), "{ctx}"),
            _ => panic!("{ctx}: Option mismatch got={got:?} expected={expected:?}"),
        }
    }

    /// Deterministic SplitMix64 generator for reproducible stress testing.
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

    fn check_all_f64(a: &[f64], b: &[f64], c: &[f64], label: &str) {
        let len = a.len();
        let has_512 = avx512::has_avx512f();
        let has_2 = x86_64::has_avx2_fma();

        // Linear scale (mul & div)
        for (scale, div) in [(1.8_f64, false), (0.0254, true), (1.0, false), (-3.5, true)] {
            let mut port = vec![0.0; len];
            portable::linear_scale_f64(a, &mut port, scale, div);
            if has_512 {
                let mut out = vec![0.0; len];
                // SAFETY: `has_512` verified AVX-512F + AVX2 + FMA.
                unsafe { avx512::linear_scale_f64(a, &mut out, scale, div) };
                for i in 0..len {
                    assert_f64_bits_or_nan(out[i], port[i], &format!("{label} avx512 scale i={i}"));
                }
            }
            if has_2 {
                let mut out = vec![0.0; len];
                // SAFETY: `has_2` verified AVX2 + FMA.
                unsafe { x86_64::avx2::linear_scale_f64(a, &mut out, scale, div) };
                for i in 0..len {
                    assert_f64_bits_or_nan(out[i], port[i], &format!("{label} avx2 scale i={i}"));
                }
            }
        }

        // Affine (forward & inverse, scale == 1 and scale != 1)
        for (scale, offset, inv) in [
            (1.0, 273.15, false),
            (1.0, 273.15, true),
            (1.8, 32.0, false),
            (1.8, 32.0, true),
        ] {
            let mut port = vec![0.0; len];
            portable::affine_f64(a, &mut port, scale, offset, inv);
            if has_512 {
                let mut out = vec![0.0; len];
                // SAFETY: `has_512` verified AVX-512F + AVX2 + FMA.
                unsafe { avx512::affine_f64(a, &mut out, scale, offset, inv) };
                for i in 0..len {
                    assert_f64_bits_or_nan(
                        out[i],
                        port[i],
                        &format!("{label} avx512 affine i={i}"),
                    );
                }
            }
            if has_2 {
                let mut out = vec![0.0; len];
                // SAFETY: `has_2` verified AVX2 + FMA.
                unsafe { x86_64::avx2::affine_f64(a, &mut out, scale, offset, inv) };
                for i in 0..len {
                    assert_f64_bits_or_nan(out[i], port[i], &format!("{label} avx2 affine i={i}"));
                }
            }
        }

        // axpy, axpby, fma, abs, clamp
        let mut y_port = b.to_vec();
        portable::axpy_f64(-2.75, a, &mut y_port);
        let mut ab_port = vec![0.0; len];
        portable::axpby_f64(1.375, a, -0.625, b, &mut ab_port);
        let mut fma_port = vec![0.0; len];
        portable::fma_f64(a, b, c, &mut fma_port);
        let mut abs_port = vec![0.0; len];
        portable::abs_f64(a, &mut abs_port);
        let mut cl_port = vec![0.0; len];
        portable::clamp_f64(a, &mut cl_port, -1.5, 2.5);

        if has_512 {
            let mut y = b.to_vec();
            let mut ab = vec![0.0; len];
            let mut fm = vec![0.0; len];
            let mut abso = vec![0.0; len];
            let mut cl = vec![0.0; len];
            // SAFETY: `has_512` verified AVX-512F + AVX2 + FMA.
            unsafe {
                avx512::axpy_f64(-2.75, a, &mut y);
                avx512::axpby_f64(1.375, a, -0.625, b, &mut ab);
                avx512::fma_f64(a, b, c, &mut fm);
                avx512::abs_f64(a, &mut abso);
                avx512::clamp_f64(a, &mut cl, -1.5, 2.5);
            }
            for i in 0..len {
                assert_f64_bits_or_nan(y[i], y_port[i], &format!("{label} avx512 axpy i={i}"));
                assert_f64_bits_or_nan(ab[i], ab_port[i], &format!("{label} avx512 axpby i={i}"));
                assert_f64_bits_or_nan(fm[i], fma_port[i], &format!("{label} avx512 fma i={i}"));
                assert_eq!(
                    abso[i].to_bits(),
                    abs_port[i].to_bits(),
                    "{label} avx512 abs i={i}"
                );
                assert_eq!(
                    cl[i].to_bits(),
                    cl_port[i].to_bits(),
                    "{label} avx512 clamp i={i}"
                );
            }
        }
        if has_2 {
            let mut y = b.to_vec();
            let mut ab = vec![0.0; len];
            let mut fm = vec![0.0; len];
            let mut abso = vec![0.0; len];
            let mut cl = vec![0.0; len];
            // SAFETY: `has_2` verified AVX2 + FMA.
            unsafe {
                x86_64::avx2::axpy_f64(-2.75, a, &mut y);
                x86_64::avx2::axpby_f64(1.375, a, -0.625, b, &mut ab);
                x86_64::avx2::fma_f64(a, b, c, &mut fm);
                x86_64::avx2::abs_f64(a, &mut abso);
                x86_64::avx2::clamp_f64(a, &mut cl, -1.5, 2.5);
            }
            for i in 0..len {
                assert_f64_bits_or_nan(y[i], y_port[i], &format!("{label} avx2 axpy i={i}"));
                assert_f64_bits_or_nan(ab[i], ab_port[i], &format!("{label} avx2 axpby i={i}"));
                assert_f64_bits_or_nan(fm[i], fma_port[i], &format!("{label} avx2 fma i={i}"));
                assert_eq!(
                    abso[i].to_bits(),
                    abs_port[i].to_bits(),
                    "{label} avx2 abs i={i}"
                );
                assert_eq!(
                    cl[i].to_bits(),
                    cl_port[i].to_bits(),
                    "{label} avx2 clamp i={i}"
                );
            }
        }

        // Reductions
        let fin_p = portable::all_finite_f64(a);
        let mm_p = portable::min_max_f64(a);
        let ma_p = portable::max_abs_f64(a);
        let sum_p = portable::sum_blocked_neumaier_f64(a);
        let sa_p = portable::sum_abs_f64(a);
        let dot_p = portable::dot_blocked_neumaier_f64(a, b);
        let l2_p = portable::norm_l2_f64(a);

        if has_512 {
            // SAFETY: `has_512` verified AVX-512F + AVX2 + FMA.
            unsafe {
                assert_eq!(
                    avx512::all_finite_f64(a),
                    fin_p,
                    "{label} avx512 all_finite"
                );
                assert_opt_pair_f64(
                    avx512::min_max_f64(a),
                    mm_p,
                    &format!("{label} avx512 min_max"),
                );
                assert_opt_f64(
                    avx512::max_abs_f64(a),
                    ma_p,
                    &format!("{label} avx512 max_abs"),
                );
                assert_f64_bits_or_nan(
                    avx512::sum_blocked_neumaier_f64(a),
                    sum_p,
                    &format!("{label} avx512 sum"),
                );
                assert_f64_bits_or_nan(
                    avx512::sum_abs_f64(a),
                    sa_p,
                    &format!("{label} avx512 sum_abs"),
                );
                assert_f64_bits_or_nan(
                    avx512::dot_blocked_neumaier_f64(a, b),
                    dot_p,
                    &format!("{label} avx512 dot"),
                );
                assert_f64_bits_or_nan(
                    avx512::norm_l2_f64(a),
                    l2_p,
                    &format!("{label} avx512 norm_l2"),
                );
            }
        }
        if has_2 {
            // SAFETY: `has_2` verified AVX2 + FMA.
            unsafe {
                assert_eq!(
                    x86_64::avx2::all_finite_f64(a),
                    fin_p,
                    "{label} avx2 all_finite"
                );
                assert_opt_pair_f64(
                    x86_64::avx2::min_max_f64(a),
                    mm_p,
                    &format!("{label} avx2 min_max"),
                );
                assert_opt_f64(
                    x86_64::avx2::max_abs_f64(a),
                    ma_p,
                    &format!("{label} avx2 max_abs"),
                );
                assert_f64_bits_or_nan(
                    x86_64::avx2::sum_blocked_neumaier_f64(a),
                    sum_p,
                    &format!("{label} avx2 sum"),
                );
                assert_f64_bits_or_nan(
                    x86_64::avx2::sum_abs_f64(a),
                    sa_p,
                    &format!("{label} avx2 sum_abs"),
                );
                assert_f64_bits_or_nan(
                    x86_64::avx2::dot_blocked_neumaier_f64(a, b),
                    dot_p,
                    &format!("{label} avx2 dot"),
                );
                assert_f64_bits_or_nan(
                    x86_64::avx2::norm_l2_f64(a),
                    l2_p,
                    &format!("{label} avx2 norm_l2"),
                );
            }
        }
    }

    fn check_all_f32(a: &[f32], b: &[f32], c: &[f32], label: &str) {
        let len = a.len();
        let has_512 = avx512::has_avx512f();
        let has_2 = x86_64::has_avx2_fma();

        for (scale, div) in [(1.8_f64, false), (0.0254, true), (1.0, false), (-3.5, true)] {
            let mut port = vec![0.0_f32; len];
            portable::linear_scale_f32(a, &mut port, scale, div);
            if has_512 {
                let mut out = vec![0.0_f32; len];
                // SAFETY: `has_512` verified AVX-512F + AVX2 + FMA.
                unsafe { avx512::linear_scale_f32(a, &mut out, scale, div) };
                for i in 0..len {
                    assert_f32_bits_or_nan(
                        out[i],
                        port[i],
                        &format!("{label} avx512 scale32 i={i}"),
                    );
                }
            }
            if has_2 {
                let mut out = vec![0.0_f32; len];
                // SAFETY: `has_2` verified AVX2 + FMA.
                unsafe { x86_64::avx2::linear_scale_f32(a, &mut out, scale, div) };
                for i in 0..len {
                    assert_f32_bits_or_nan(out[i], port[i], &format!("{label} avx2 scale32 i={i}"));
                }
            }
        }

        for (scale, offset, inv) in [
            (1.0, 273.15, false),
            (1.0, 273.15, true),
            (1.8, 32.0, false),
            (1.8, 32.0, true),
        ] {
            let mut port = vec![0.0_f32; len];
            portable::affine_f32(a, &mut port, scale, offset, inv);
            if has_512 {
                let mut out = vec![0.0_f32; len];
                // SAFETY: `has_512` verified AVX-512F + AVX2 + FMA.
                unsafe { avx512::affine_f32(a, &mut out, scale, offset, inv) };
                for i in 0..len {
                    assert_f32_bits_or_nan(
                        out[i],
                        port[i],
                        &format!("{label} avx512 affine32 i={i}"),
                    );
                }
            }
            if has_2 {
                let mut out = vec![0.0_f32; len];
                // SAFETY: `has_2` verified AVX2 + FMA.
                unsafe { x86_64::avx2::affine_f32(a, &mut out, scale, offset, inv) };
                for i in 0..len {
                    assert_f32_bits_or_nan(
                        out[i],
                        port[i],
                        &format!("{label} avx2 affine32 i={i}"),
                    );
                }
            }
        }

        let mut y_port = b.to_vec();
        portable::axpy_f32(-2.75, a, &mut y_port);
        let mut ab_port = vec![0.0_f32; len];
        portable::axpby_f32(1.375, a, -0.625, b, &mut ab_port);
        let mut fma_port = vec![0.0_f32; len];
        portable::fma_f32(a, b, c, &mut fma_port);
        let mut abs_port = vec![0.0_f32; len];
        portable::abs_f32(a, &mut abs_port);
        let mut cl_port = vec![0.0_f32; len];
        portable::clamp_f32(a, &mut cl_port, -1.5, 2.5);

        if has_512 {
            let mut y = b.to_vec();
            let mut ab = vec![0.0_f32; len];
            let mut fm = vec![0.0_f32; len];
            let mut abso = vec![0.0_f32; len];
            let mut cl = vec![0.0_f32; len];
            // SAFETY: `has_512` verified AVX-512F + AVX2 + FMA.
            unsafe {
                avx512::axpy_f32(-2.75, a, &mut y);
                avx512::axpby_f32(1.375, a, -0.625, b, &mut ab);
                avx512::fma_f32(a, b, c, &mut fm);
                avx512::abs_f32(a, &mut abso);
                avx512::clamp_f32(a, &mut cl, -1.5, 2.5);
            }
            for i in 0..len {
                assert_f32_bits_or_nan(y[i], y_port[i], &format!("{label} avx512 axpy32 i={i}"));
                assert_f32_bits_or_nan(ab[i], ab_port[i], &format!("{label} avx512 axpby32 i={i}"));
                assert_f32_bits_or_nan(fm[i], fma_port[i], &format!("{label} avx512 fma32 i={i}"));
                assert_eq!(
                    abso[i].to_bits(),
                    abs_port[i].to_bits(),
                    "{label} avx512 abs32 i={i}"
                );
                assert_eq!(
                    cl[i].to_bits(),
                    cl_port[i].to_bits(),
                    "{label} avx512 clamp32 i={i}"
                );
            }
        }
        if has_2 {
            let mut y = b.to_vec();
            let mut ab = vec![0.0_f32; len];
            let mut fm = vec![0.0_f32; len];
            let mut abso = vec![0.0_f32; len];
            let mut cl = vec![0.0_f32; len];
            // SAFETY: `has_2` verified AVX2 + FMA.
            unsafe {
                x86_64::avx2::axpy_f32(-2.75, a, &mut y);
                x86_64::avx2::axpby_f32(1.375, a, -0.625, b, &mut ab);
                x86_64::avx2::fma_f32(a, b, c, &mut fm);
                x86_64::avx2::abs_f32(a, &mut abso);
                x86_64::avx2::clamp_f32(a, &mut cl, -1.5, 2.5);
            }
            for i in 0..len {
                assert_f32_bits_or_nan(y[i], y_port[i], &format!("{label} avx2 axpy32 i={i}"));
                assert_f32_bits_or_nan(ab[i], ab_port[i], &format!("{label} avx2 axpby32 i={i}"));
                assert_f32_bits_or_nan(fm[i], fma_port[i], &format!("{label} avx2 fma32 i={i}"));
                assert_eq!(
                    abso[i].to_bits(),
                    abs_port[i].to_bits(),
                    "{label} avx2 abs32 i={i}"
                );
                assert_eq!(
                    cl[i].to_bits(),
                    cl_port[i].to_bits(),
                    "{label} avx2 clamp32 i={i}"
                );
            }
        }

        let fin_p = portable::all_finite_f32(a);
        let mm_p = portable::min_max_f32(a);
        let ma_p = portable::max_abs_f32(a);
        let sum_p = portable::sum_blocked_neumaier_f32(a);
        let sa_p = portable::sum_abs_f32(a);
        let dot_p = portable::dot_blocked_neumaier_f32(a, b);
        let l2_p = portable::norm_l2_f32(a);

        if has_512 {
            // SAFETY: `has_512` verified AVX-512F + AVX2 + FMA.
            unsafe {
                assert_eq!(
                    avx512::all_finite_f32(a),
                    fin_p,
                    "{label} avx512 all_finite32"
                );
                assert_opt_pair_f32(
                    avx512::min_max_f32(a),
                    mm_p,
                    &format!("{label} avx512 min_max32"),
                );
                assert_opt_f32(
                    avx512::max_abs_f32(a),
                    ma_p,
                    &format!("{label} avx512 max_abs32"),
                );
                assert_f32_bits_or_nan(
                    avx512::sum_blocked_neumaier_f32(a),
                    sum_p,
                    &format!("{label} avx512 sum32"),
                );
                assert_f32_bits_or_nan(
                    avx512::sum_abs_f32(a),
                    sa_p,
                    &format!("{label} avx512 sum_abs32"),
                );
                assert_f32_bits_or_nan(
                    avx512::dot_blocked_neumaier_f32(a, b),
                    dot_p,
                    &format!("{label} avx512 dot32"),
                );
                assert_f32_bits_or_nan(
                    avx512::norm_l2_f32(a),
                    l2_p,
                    &format!("{label} avx512 norm_l2_32"),
                );
            }
        }
        if has_2 {
            // SAFETY: `has_2` verified AVX2 + FMA.
            unsafe {
                assert_eq!(
                    x86_64::avx2::all_finite_f32(a),
                    fin_p,
                    "{label} avx2 all_finite32"
                );
                assert_opt_pair_f32(
                    x86_64::avx2::min_max_f32(a),
                    mm_p,
                    &format!("{label} avx2 min_max32"),
                );
                assert_opt_f32(
                    x86_64::avx2::max_abs_f32(a),
                    ma_p,
                    &format!("{label} avx2 max_abs32"),
                );
                assert_f32_bits_or_nan(
                    x86_64::avx2::sum_blocked_neumaier_f32(a),
                    sum_p,
                    &format!("{label} avx2 sum32"),
                );
                assert_f32_bits_or_nan(
                    x86_64::avx2::sum_abs_f32(a),
                    sa_p,
                    &format!("{label} avx2 sum_abs32"),
                );
                assert_f32_bits_or_nan(
                    x86_64::avx2::dot_blocked_neumaier_f32(a, b),
                    dot_p,
                    &format!("{label} avx2 dot32"),
                );
                assert_f32_bits_or_nan(
                    x86_64::avx2::norm_l2_f32(a),
                    l2_p,
                    &format!("{label} avx2 norm_l2_32"),
                );
            }
        }
    }

    #[test]
    fn exhaustive_lengths_0_to_131_and_unaligned_offsets() {
        let mut rng = Rng(0xDEAD_BEEF_CAFE_BABEu64);
        let base_a64: Vec<f64> = (0..150).map(|_| rng.next_f64()).collect();
        let base_b64: Vec<f64> = (0..150).map(|_| rng.next_f64()).collect();
        let base_c64: Vec<f64> = (0..150).map(|_| rng.next_f64()).collect();
        let base_a32: Vec<f32> = base_a64.iter().map(|&x| x as f32).collect();
        let base_b32: Vec<f32> = base_b64.iter().map(|&x| x as f32).collect();
        let base_c32: Vec<f32> = base_c64.iter().map(|&x| x as f32).collect();

        for len in 0..=131 {
            // Rotate starting offset 0..16 so unaligned loads/stores cross 64-byte boundaries.
            let off = len % 16;
            check_all_f64(
                &base_a64[off..off + len],
                &base_b64[off..off + len],
                &base_c64[off..off + len],
                &format!("rand64 len={len} off={off}"),
            );
            check_all_f32(
                &base_a32[off..off + len],
                &base_b32[off..off + len],
                &base_c32[off..off + len],
                &format!("rand32 len={len} off={off}"),
            );
        }

        // Explicitly exercise every alignment offset 0..=15 for a multi-ZMM slice.
        for off in 0..=15 {
            check_all_f64(
                &base_a64[off..off + 73],
                &base_b64[off..off + 73],
                &base_c64[off..off + 73],
                &format!("unaligned64 off={off}"),
            );
            check_all_f32(
                &base_a32[off..off + 73],
                &base_b32[off..off + 73],
                &base_c32[off..off + 73],
                &format!("unaligned32 off={off}"),
            );
        }
    }

    #[test]
    fn adversarial_cancellation_and_extreme_ieee_edge_cases() {
        // 1. Shewchuk / Ogita-Rump-Oishi severe cancellation in both strided and lane-local patterns.
        for len in [1, 4, 7, 8, 12, 15, 16, 17, 31, 32, 33, 63, 64, 65, 131] {
            let mut shewchuk64 = Vec::with_capacity(len);
            let mut oro_b64 = Vec::with_capacity(len);
            let mut fma_c64 = Vec::with_capacity(len);
            for i in 0..len {
                // Alternating ±1e16 within the SAME lane (period 8) plus tiny residuals.
                let v = match (i / 4) % 4 {
                    0 => 1e16 + (i as f64) * 1e-3,
                    1 => 1.0 + f64::EPSILON * (i as f64),
                    2 => -1e16,
                    _ => -0.5 + (i as f64) * 1e-12,
                };
                shewchuk64.push(v);
                oro_b64.push(if i % 2 == 0 {
                    1.0 + f64::EPSILON
                } else {
                    1.0 - f64::EPSILON
                });
                fma_c64.push(-1.0);
            }
            check_all_f64(
                &shewchuk64,
                &oro_b64,
                &fma_c64,
                &format!("shewchuk64 len={len}"),
            );

            let shewchuk32: Vec<f32> = (0..len)
                .map(|i| match (i / 4) % 4 {
                    0 => 1e7_f32,
                    1 => 1.0_f32 + f32::EPSILON * (i as f32),
                    2 => -1e7_f32,
                    _ => 0.25_f32,
                })
                .collect();
            let oro_b32: Vec<f32> = (0..len)
                .map(|i| {
                    if i % 2 == 0 {
                        1.0 + f32::EPSILON
                    } else {
                        1.0 - f32::EPSILON
                    }
                })
                .collect();
            let fma_c32 = vec![-1.0_f32; len];
            check_all_f32(
                &shewchuk32,
                &oro_b32,
                &fma_c32,
                &format!("shewchuk32 len={len}"),
            );
        }

        // 2. Near-MAX cancellation (where naive TwoSum `s - a` could overflow), lane-merge overflow,
        //    subnormals, norm_l2 threshold boundaries, ±0.0, ±inf, qNaN, sNaN, negative NaN.
        let snan64 = f64::from_bits(0x7FF0_0000_0000_0001);
        let neg_snan64 = f64::from_bits(0xFFF0_0000_0000_0001);
        let payload_nan64 = f64::from_bits(0xFFF8_1234_5678_9ABC);

        let special_slices_f64: Vec<Vec<f64>> = vec![
            vec![],
            vec![0.0; 65],
            vec![-0.0; 65],
            vec![0.0, -0.0],
            vec![-0.0, 0.0],
            {
                let mut v = vec![0.0; 65];
                v[64] = -0.0;
                v
            },
            {
                let mut v = vec![-0.0; 65];
                v[64] = 0.0;
                v
            },
            {
                let mut v = vec![-5.0; 35];
                v[17] = -0.0;
                v[34] = 0.0;
                v
            },
            {
                let mut v = vec![5.0; 35];
                v[17] = 0.0;
                v[34] = -0.0;
                v
            },
            vec![f64::NAN; 65],
            vec![
                snan64,
                neg_snan64,
                payload_nan64,
                f64::NAN,
                snan64,
                payload_nan64,
                neg_snan64,
                f64::NAN,
                snan64,
            ],
            vec![f64::INFINITY; 19],
            vec![f64::NEG_INFINITY; 19],
            vec![
                f64::INFINITY,
                f64::NEG_INFINITY,
                1.0,
                2.0,
                3.0,
                4.0,
                5.0,
                6.0,
                7.0,
            ],
            vec![
                f64::INFINITY,
                f64::NAN,
                1.0,
                2.0,
                3.0,
                4.0,
                5.0,
                6.0,
                7.0,
                8.0,
                9.0,
            ],
            // Near-overflow cancellation in lane 0
            vec![
                f64::MAX,
                1.0,
                -1.0,
                0.0,
                -f64::MAX * 0.5,
                2.0,
                -2.0,
                0.0,
                -f64::MAX * 0.5,
                3.0,
                -3.0,
                0.0,
                1e308,
                -1e308,
                1e308,
                -1e308,
                -1e308,
                1e308,
                -1e308,
                1e308,
            ],
            // Lane-merge overflow
            vec![1e308, 1e308, -1e308, -1e308, 1.0, 2.0, 3.0, 4.0, 5.0],
            // Subnormals and norm_l2 thresholds (exact, just above, just below)
            vec![f64::from_bits(1); 37],
            vec![
                -f64::from_bits(1),
                f64::from_bits(3),
                -f64::MIN_POSITIVE,
                f64::MIN_POSITIVE,
                3e-300,
                -4e-300,
                5e-300,
                -6e-300,
                7e-300,
            ],
            vec![
                3e300, -4e300, 1e299, -2e299, 5e300, -1e300, 2e300, -3e300, 4e300,
            ],
            vec![F64_HI_THRESH; 25],
            vec![F64_HI_THRESH * 2.0; 25],
            vec![F64_LO_THRESH; 25],
            vec![F64_LO_THRESH * 0.5; 25],
        ];

        for (idx, slice) in special_slices_f64.iter().enumerate() {
            let b: Vec<f64> = slice.iter().rev().copied().collect();
            let c = vec![1.0; slice.len()];
            check_all_f64(slice, &b, &c, &format!("special64[{idx}]"));
        }

        // Single NaN / Inf / ±0.0 placed at EVERY lane index 0..68 for min_max, max_abs, all_finite, norm_l2.
        for pos in 0..68 {
            for &val in &[
                f64::NAN,
                snan64,
                neg_snan64,
                f64::INFINITY,
                f64::NEG_INFINITY,
                -0.0,
                0.0,
                f64::from_bits(1),
            ] {
                let mut v = vec![1.0_f64; 68];
                v[pos] = val;
                let z = vec![0.5_f64; 68];
                check_all_f64(
                    &v,
                    &z,
                    &z,
                    &format!("lane64 pos={pos} val={:#x}", val.to_bits()),
                );
            }
        }

        // Same thorough edge-case coverage for f32.
        let snan32 = f32::from_bits(0x7F80_0001);
        let neg_snan32 = f32::from_bits(0xFF80_0001);
        let payload_nan32 = f32::from_bits(0xFFC1_2345);

        let special_slices_f32: Vec<Vec<f32>> = vec![
            vec![],
            vec![0.0_f32; 67],
            vec![-0.0_f32; 67],
            vec![0.0_f32, -0.0_f32],
            vec![-0.0_f32, 0.0_f32],
            {
                let mut v = vec![0.0_f32; 67];
                v[66] = -0.0;
                v
            },
            {
                let mut v = vec![-0.0_f32; 67];
                v[66] = 0.0;
                v
            },
            vec![f32::NAN; 67],
            [
                snan32,
                neg_snan32,
                payload_nan32,
                f32::NAN,
                snan32,
                payload_nan32,
            ]
            .repeat(7),
            vec![f32::INFINITY; 35],
            vec![f32::NEG_INFINITY; 35],
            vec![
                f32::INFINITY,
                f32::NAN,
                1.0,
                2.0,
                3.0,
                4.0,
                5.0,
                6.0,
                7.0,
                8.0,
                9.0,
                10.0,
                11.0,
                12.0,
                13.0,
                14.0,
                15.0,
                16.0,
                17.0,
            ],
            vec![
                f32::MAX,
                1.0,
                -1.0,
                0.0,
                -f32::MAX * 0.5,
                2.0,
                -2.0,
                0.0,
                -f32::MAX * 0.5,
                3.0,
                -3.0,
                0.0,
                2e38,
                -2e38,
                2e38,
                -2e38,
                -2e38,
                2e38,
                -2e38,
                2e38,
            ],
            vec![3e38_f32, 3e38, -3e38, -3e38, 1.0, 2.0, 3.0, 4.0, 5.0],
            vec![f32::from_bits(1); 37],
            [
                3e-35_f32,
                -4e-35,
                f32::from_bits(1),
                -f32::from_bits(3),
                5e-35,
            ]
            .repeat(8),
            [3e35_f32, -4e35, 1e34, -2e34, 5e35].repeat(8),
            vec![F32_HI_THRESH; 35],
            vec![F32_HI_THRESH * 2.0; 35],
            vec![F32_LO_THRESH; 35],
            vec![F32_LO_THRESH * 0.5; 35],
        ];

        for (idx, slice) in special_slices_f32.iter().enumerate() {
            let b: Vec<f32> = slice.iter().rev().copied().collect();
            let c = vec![1.0_f32; slice.len()];
            check_all_f32(slice, &b, &c, &format!("special32[{idx}]"));
        }

        for pos in 0..68 {
            for &val in &[
                f32::NAN,
                snan32,
                neg_snan32,
                f32::INFINITY,
                f32::NEG_INFINITY,
                -0.0_f32,
                0.0_f32,
                f32::from_bits(1),
            ] {
                let mut v = vec![1.0_f32; 68];
                v[pos] = val;
                let z = vec![0.5_f32; 68];
                check_all_f32(
                    &v,
                    &z,
                    &z,
                    &format!("lane32 pos={pos} val={:#x}", val.to_bits()),
                );
            }
        }
    }
}

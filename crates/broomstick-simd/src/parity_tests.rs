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

use std::vec;
use std::vec::Vec;

use super::{neon, portable};

#[test]
fn neon_and_portable_kernels_are_bit_identical_across_lengths_and_edge_values() {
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

        for (scale, div) in linear_cases {
            let mut out_neon = vec![0.0_f64; len];
            let mut out_port = vec![0.0_f64; len];

            neon::linear_scale_f64(&src64, &mut out_neon, scale, div);
            portable::linear_scale_f64(&src64, &mut out_port, scale, div);

            for i in 0..len {
                assert_eq!(
                    out_neon[i].to_bits(),
                    out_port[i].to_bits(),
                    "len={len} i={i}"
                );
            }
        }

        for (scale, offset, inv) in affine_cases {
            let mut out_neon = vec![0.0_f64; len];
            let mut out_port = vec![0.0_f64; len];

            neon::affine_f64(&src64, &mut out_neon, scale, offset, inv);
            portable::affine_f64(&src64, &mut out_port, scale, offset, inv);

            for i in 0..len {
                assert_eq!(
                    out_neon[i].to_bits(),
                    out_port[i].to_bits(),
                    "affine len={len} i={i}"
                );
            }
        }

        assert_eq!(
            neon::all_finite_f64(&src64),
            portable::all_finite_f64(&src64)
        );
        assert_eq!(
            neon::min_max_f64(&src64).map(|(a, b)| (a.to_bits(), b.to_bits())),
            portable::min_max_f64(&src64).map(|(a, b)| (a.to_bits(), b.to_bits()))
        );
        assert_eq!(
            neon::sum_blocked_neumaier_f64(&src64).to_bits(),
            portable::sum_blocked_neumaier_f64(&src64).to_bits()
        );
        assert_eq!(
            neon::dot_blocked_neumaier_f64(&src64, &rhs64).to_bits(),
            portable::dot_blocked_neumaier_f64(&src64, &rhs64).to_bits()
        );

        let src32: Vec<f32> = src64.iter().map(|&x| x as f32).collect();
        let rhs32: Vec<f32> = rhs64.iter().map(|&x| x as f32).collect();

        for (scale, div) in linear_cases {
            let mut out_neon = vec![0.0_f32; len];
            let mut out_port = vec![0.0_f32; len];

            neon::linear_scale_f32(&src32, &mut out_neon, scale, div);
            portable::linear_scale_f32(&src32, &mut out_port, scale, div);

            for i in 0..len {
                assert_eq!(
                    out_neon[i].to_bits(),
                    out_port[i].to_bits(),
                    "f32 len={len} i={i}"
                );
            }
        }

        for (scale, offset, inv) in affine_cases {
            let mut out_neon = vec![0.0_f32; len];
            let mut out_port = vec![0.0_f32; len];

            neon::affine_f32(&src32, &mut out_neon, scale, offset, inv);
            portable::affine_f32(&src32, &mut out_port, scale, offset, inv);

            for i in 0..len {
                assert_eq!(
                    out_neon[i].to_bits(),
                    out_port[i].to_bits(),
                    "f32 affine len={len} i={i}"
                );
            }
        }

        assert_eq!(
            neon::all_finite_f32(&src32),
            portable::all_finite_f32(&src32)
        );
        assert_eq!(
            neon::min_max_f32(&src32).map(|(a, b)| (a.to_bits(), b.to_bits())),
            portable::min_max_f32(&src32).map(|(a, b)| (a.to_bits(), b.to_bits()))
        );
        assert_eq!(
            neon::sum_blocked_neumaier_f32(&src32).to_bits(),
            portable::sum_blocked_neumaier_f32(&src32).to_bits()
        );
        assert_eq!(
            neon::dot_blocked_neumaier_f32(&src32, &rhs32).to_bits(),
            portable::dot_blocked_neumaier_f32(&src32, &rhs32).to_bits()
        );
    }

    // Non-finite, NaN-ignoring min_max, all-NaN, and signed-zero parity tests:
    let edge_cases: [&[f64]; 6] = [
        &[0.0, -0.0, 0.0, -0.0, 0.0],
        &[-0.0, 0.0],
        &[f64::NAN, 3.0, -2.0, f64::NAN, 7.0],
        &[f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN],
        &[1.0, f64::INFINITY, -3.0, 4.0, 5.0],
        &[1.0, f64::NEG_INFINITY, f64::NAN, 2.0, 9.0],
    ];

    for case in edge_cases {
        assert_eq!(neon::all_finite_f64(case), portable::all_finite_f64(case));

        let nm = neon::min_max_f64(case).unwrap();
        let pm = portable::min_max_f64(case).unwrap();

        if nm.0.is_nan() {
            assert!(pm.0.is_nan() && pm.1.is_nan() && nm.1.is_nan());
        } else {
            assert_eq!(nm.0.to_bits(), pm.0.to_bits(), "case={case:?}");
            assert_eq!(nm.1.to_bits(), pm.1.to_bits(), "case={case:?}");
        }

        let ns = neon::sum_blocked_neumaier_f64(case);
        let ps = portable::sum_blocked_neumaier_f64(case);

        assert_eq!(ns.is_nan(), ps.is_nan());

        if !ns.is_nan() {
            assert_eq!(ns.to_bits(), ps.to_bits());
        }
    }
}

macro_rules! scan_parity {
    ($test:ident, $float:ident, $min_max:ident, $finite:ident, $signaling:expr) => {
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

                            assert_eq!(neon::$finite(input), portable::$finite(input));

                            let bits =
                                |(min, max): ($float, $float)| (min.to_bits(), max.to_bits());
                            assert_eq!(
                                neon::$min_max(input).map(bits),
                                portable::$min_max(input).map(bits),
                                "len={len}, lane={lane}, value={:#x}",
                                value.to_bits()
                            );
                        }
                    }
                }
            }
        }
    };
}

scan_parity!(scans_f32, f32, min_max_f32, all_finite_f32, 0x7f80_0001);
scan_parity!(
    scans_f64,
    f64,
    min_max_f64,
    all_finite_f64,
    0x7ff0_0000_0000_0001
);

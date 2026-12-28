//! Unit tests for hardware rounding control and cross-ISA batch parity.

#[test]
fn with_nearest_forwards_inputs_and_result() {
    let parsed: (f64, f64) = super::with_nearest("1.25", "2.5", |a, b| {
        (a.parse().unwrap(), b.parse().unwrap())
    });

    assert_eq!(parsed, (1.25, 2.5));
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[test]
fn control_is_restored_on_unwind() {
    let original = super::arch::control();

    for mode in [original, 2u64 << 22, 3u64 << 22] {
        super::arch::set_control(mode);
        let saved = super::arch::control();

        let result = std::panic::catch_unwind(|| {
            let _batch = super::Batch::new();
            panic!("unwind scope");
        });

        assert!(result.is_err());
        assert_eq!(super::arch::control(), saved);
    }

    super::arch::set_control(original);
    assert_eq!(super::arch::control(), original);
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[test]
fn nearest_scope_restores_an_enclosing_scope_on_success_and_unwind() {
    let original = super::arch::control();
    super::arch::set_control(super::arch::UPWARD);
    let saved = super::arch::control();

    let pair = super::with_nearest("1.25", "2.5", |a, b| {
        assert_eq!((a, b), ("1.25", "2.5"));
        assert_eq!(super::arch::control(), 0);
        (a.len(), b.len())
    });

    assert_eq!(pair, (4, 3));
    assert_eq!(super::arch::control(), saved);

    let result = std::panic::catch_unwind(|| {
        super::with_nearest("", "", |_, _| panic!("nearest unwind"));
    });

    assert!(result.is_err());
    assert_eq!(super::arch::control(), saved);

    super::arch::set_control(original);
    assert_eq!(super::arch::control(), original);
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[test]
fn x86_64_batch_control_is_restored_on_unwind() {
    let original = super::arch::control();

    for mode in [
        original,
        0x1F80 | (1 << 13),
        0x1F80 | (3 << 13) | (1 << 15) | (1 << 6),
    ] {
        super::arch::set_control(mode);
        let saved = super::arch::control();

        let result = std::panic::catch_unwind(|| {
            let _batch = super::Batch::new();
            assert_eq!(super::arch::control() & 0xFFC0, super::arch::UPWARD);
            panic!("x86_64 batch unwind");
        });

        assert!(result.is_err());
        assert_eq!(super::arch::control() & 0xFFC0, saved & 0xFFC0);
    }

    super::arch::set_control(original);
    assert_eq!(super::arch::control() & 0xFFC0, original & 0xFFC0);
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[test]
fn x86_64_nearest_scope_restores_mxcsr_on_success_and_unwind() {
    const DEFAULT_MXCSR: u32 = 0x1F80;
    const UPWARD_FTZ_DAZ: u32 = 0x1F80 | (2 << 13) | (1 << 15) | (1 << 6);

    fn read_mxcsr() -> u32 {
        let mut value: u32 = 0;

        // SAFETY: reads the thread-local MXCSR register into a stack slot.
        unsafe {
            std::arch::asm!(
                "stmxcsr [{ptr}]",
                ptr = in(reg) &mut value,
                options(nostack, preserves_flags)
            );
        }

        value
    }

    fn write_mxcsr(value: u32) {
        // SAFETY: updates only this thread's MXCSR control bits.
        unsafe {
            std::arch::asm!(
                "ldmxcsr [{ptr}]",
                ptr = in(reg) &value,
                options(nostack, preserves_flags)
            );
        }
    }

    struct Restore(u32);

    impl Drop for Restore {
        fn drop(&mut self) {
            write_mxcsr(self.0);
        }
    }

    let original = read_mxcsr();
    let _restore = Restore(original);

    write_mxcsr(UPWARD_FTZ_DAZ);
    let saved = read_mxcsr();

    let pair = super::with_nearest("1.25", "2.5", |a, b| {
        assert_eq!((a, b), ("1.25", "2.5"));
        assert_eq!(read_mxcsr() & 0xFFC0, DEFAULT_MXCSR);
        (a.len(), b.len())
    });

    assert_eq!(pair, (4, 3));
    assert_eq!(read_mxcsr() & 0xFFC0, saved & 0xFFC0);

    let result = std::panic::catch_unwind(|| {
        super::with_nearest("", "", |_, _| panic!("nearest unwind"));
    });

    assert!(result.is_err());
    assert_eq!(read_mxcsr() & 0xFFC0, saved & 0xFFC0);
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[test]
fn x86_64_simd_batch_elementwise_and_mul_add_match_scalar_across_lengths_and_regimes() {
    use crate::{Interval, add_into, checked_div_into, dot, mul_into, sub_into};

    let samples_f64 = [
        Interval::<f64>::from_bounds(-1.25, 2.5).unwrap(),
        Interval::<f64>::from_bounds(0.5, 1.5).unwrap(),
        Interval::<f64>::from_bounds(-3.0, -0.25).unwrap(),
        Interval::<f64>::point(0.0).unwrap(),
        Interval::<f64>::from_bounds(f64::from_bits(1), f64::MIN_POSITIVE).unwrap(),
        Interval::<f64>::from_bounds(-1e200, 1e200).unwrap(),
        Interval::<f64>::from_bounds(f64::NEG_INFINITY, 1.0).unwrap(),
        Interval::<f64>::empty(),
        Interval::<f64>::point(1.0 / 3.0).unwrap(),
        Interval::<f64>::from_bounds(1e-300, 1e-290).unwrap(),
    ];

    for len in [0_usize, 1, 3, 4, 7, 8, 9, 15, 16, 31, 32, 33, 45, 64, 67] {
        let lhs: std::vec::Vec<_> = (0..len)
            .map(|i| samples_f64[i % samples_f64.len()])
            .collect();
        let rhs: std::vec::Vec<_> = (0..len)
            .map(|i| samples_f64[(i * 3 + 1) % samples_f64.len()])
            .collect();
        let mut out = std::vec![Interval::ZERO; len];

        add_into(&lhs, &rhs, &mut out).unwrap();

        for i in 0..len {
            assert_eq!(out[i], lhs[i] + rhs[i], "f64 add mismatch len={len} i={i}");
        }

        sub_into(&lhs, &rhs, &mut out).unwrap();

        for i in 0..len {
            assert_eq!(out[i], lhs[i] - rhs[i], "f64 sub mismatch len={len} i={i}");
        }

        mul_into(&lhs, &rhs, &mut out).unwrap();

        for i in 0..len {
            assert_eq!(out[i], lhs[i] * rhs[i], "f64 mul mismatch len={len} i={i}");
        }

        // Finite non-zero divisors for checked_div_into and dot.
        let nz_rhs: std::vec::Vec<_> = (0..len)
            .map(|i| {
                if i % 2 == 0 {
                    Interval::<f64>::from_bounds(0.25 + 0.1 * (i as f64), 2.5 + 0.1 * (i as f64))
                        .unwrap()
                } else {
                    Interval::<f64>::from_bounds(-3.0 - 0.1 * (i as f64), -0.5).unwrap()
                }
            })
            .collect();
        let fin_lhs: std::vec::Vec<_> = (0..len)
            .map(|i| {
                Interval::<f64>::from_bounds(-2.0 + 0.05 * (i as f64), 1.5 + 0.07 * (i as f64))
                    .unwrap()
            })
            .collect();

        checked_div_into(&fin_lhs, &nz_rhs, &mut out).unwrap();

        for i in 0..len {
            assert_eq!(
                out[i],
                fin_lhs[i].checked_div(nz_rhs[i]).unwrap(),
                "f64 div mismatch len={len} i={i}"
            );
        }

        let d_batch = dot(&fin_lhs, &nz_rhs).unwrap();
        let d_scalar = fin_lhs
            .iter()
            .zip(&nz_rhs)
            .fold(Interval::ZERO, |acc, (&a, &b)| acc + a * b);
        assert_eq!(d_batch, d_scalar, "f64 dot mismatch len={len}");

        // f32 parity across lengths covering 16-wide ZMM, 8-wide YMM, and odd tails.
        let lhs32: std::vec::Vec<_> = (0..len)
            .map(|i| {
                Interval::<f32>::from_bounds(-1.5 + 0.1 * (i as f32), 2.0 + 0.05 * (i as f32))
                    .unwrap()
            })
            .collect();
        let rhs32: std::vec::Vec<_> = (0..len)
            .map(|i| {
                Interval::<f32>::from_bounds(0.5 + 0.03 * (i as f32), 1.5 + 0.04 * (i as f32))
                    .unwrap()
            })
            .collect();
        let mut out32 = std::vec![Interval::ZERO; len];

        add_into(&lhs32, &rhs32, &mut out32).unwrap();

        for i in 0..len {
            assert_eq!(
                out32[i],
                lhs32[i] + rhs32[i],
                "f32 add mismatch len={len} i={i}"
            );
        }

        sub_into(&lhs32, &rhs32, &mut out32).unwrap();

        for i in 0..len {
            assert_eq!(
                out32[i],
                lhs32[i] - rhs32[i],
                "f32 sub mismatch len={len} i={i}"
            );
        }

        mul_into(&lhs32, &rhs32, &mut out32).unwrap();

        for i in 0..len {
            assert_eq!(
                out32[i],
                lhs32[i] * rhs32[i],
                "f32 mul mismatch len={len} i={i}"
            );
        }

        checked_div_into(&lhs32, &rhs32, &mut out32).unwrap();

        for i in 0..len {
            assert_eq!(
                out32[i],
                lhs32[i].checked_div(rhs32[i]).unwrap(),
                "f32 div mismatch len={len} i={i}"
            );
        }

        let d32_batch = dot(&lhs32, &rhs32).unwrap();
        let d32_scalar = lhs32
            .iter()
            .zip(&rhs32)
            .fold(Interval::ZERO, |acc, (&a, &b)| acc + a * b);
        assert_eq!(d32_batch, d32_scalar, "f32 dot mismatch len={len}");
    }
}

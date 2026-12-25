//! Floating control registers are thread-local. This isolated test temporarily
//! changes only its worker threads' modes and restores each original register.
#![cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]

use broomstick_interval::{self as interval, Interval};
use broomstick_views::{MatrixView, MatrixViewMut};

#[cfg(target_arch = "aarch64")]
fn read_control() -> u64 {
    let value;

    // SAFETY: reads this thread's architectural FP control register with no memory effects.
    unsafe {
        std::arch::asm!("mrs {value}, fpcr", value = out(reg) value, options(nostack, preserves_flags));
    }

    value
}

#[cfg(target_arch = "aarch64")]
fn write_control(value: u64) {
    // SAFETY: updates only this thread's FPCR; `Restore` restores the original on unwind.
    unsafe {
        std::arch::asm!("msr fpcr, {value}", value = in(reg) value, options(nostack, preserves_flags));
    }
}

#[cfg(target_arch = "aarch64")]
fn alter_control(original: u64, mode: u64) -> u64 {
    (original & !(3 << 22)) | (mode << 22) | (1 << 24)
}

#[cfg(target_arch = "aarch64")]
fn control_matches(actual: u64, expected: u64) -> bool {
    actual == expected
}

#[cfg(target_arch = "x86_64")]
fn read_control() -> u64 {
    let mut value: u32 = 0;

    // SAFETY: reads this thread's architectural MXCSR into a local stack slot.
    unsafe {
        std::arch::asm!("stmxcsr [{ptr}]", ptr = in(reg) &mut value, options(nostack, preserves_flags));
    }

    u64::from(value)
}

#[cfg(target_arch = "x86_64")]
fn write_control(value: u64) {
    let word = value as u32;

    // SAFETY: updates only this thread's MXCSR; `Restore` restores the original on unwind.
    unsafe {
        std::arch::asm!("ldmxcsr [{ptr}]", ptr = in(reg) &word, options(nostack, preserves_flags));
    }
}

#[cfg(target_arch = "x86_64")]
fn alter_control(original: u64, mode: u64) -> u64 {
    // Set rounding mode (bits 13..=14) plus FTZ (bit 15) and DAZ (bit 6).
    (original & !(3 << 13)) | (mode << 13) | (1 << 15) | (1 << 6)
}

#[cfg(target_arch = "x86_64")]
fn control_matches(actual: u64, expected: u64) -> bool {
    // Ignore sticky exception status flags in bits 0..=5.
    (actual & !0x3F) == (expected & !0x3F)
}

struct Restore(u64);

impl Drop for Restore {
    fn drop(&mut self) {
        write_control(self.0);
    }
}

fn check_mode(mode: u64) {
    let original = read_control();
    let _restore = Restore(original);

    #[cfg(feature = "exact")]
    let parsed =
        Interval::<f64>::parse_bounds("1.23456789012345e-200", "1.23456789012346e-200").unwrap();
    let altered = alter_control(original, mode);

    write_control(altered);

    #[cfg(feature = "exact")]
    assert_eq!(
        Interval::<f64>::parse_bounds("1.23456789012345e-200", "1.23456789012346e-200").unwrap(),
        parsed
    );
    assert!(control_matches(read_control(), altered));

    check_f32(altered);
    check_f64(altered);
}

macro_rules! check_precision {
    ($check:ident, $f:ty, $bits:ty) => {
        fn $check(altered: u64) {
            let sign = (1 as $bits) << (<$bits>::BITS - 1);
            let tiny = Interval::point(std::hint::black_box(<$f>::from_bits(1))).unwrap();
            let half = Interval::point(0.5 as $f).unwrap();

            let bits = |x: Interval<$f>| {
                let (lo, hi) = x.bounds().unwrap();
                (lo.to_bits(), hi.to_bits())
            };

            assert_eq!(bits(tiny + tiny), (2, 2));
            assert_eq!(bits(tiny * half), (sign, 1));
            assert_eq!(tiny.midpoint().unwrap().to_bits(), 1);

            let zero_tiny = Interval::<$f>::from_bounds(0., <$f>::from_bits(1)).unwrap();
            assert_eq!(zero_tiny.midpoint().unwrap().to_bits(), sign);

            let values = [tiny; 4];
            let factors = [half; 4];
            let mut out = [Interval::empty(); 4];

            interval::mul_into(&values, &factors, &mut out).unwrap();
            assert_eq!(out.map(bits), [(sign, 1); 4]);
            assert!(control_matches(read_control(), altered));

            interval::checked_div_into(&values, &factors, &mut out).unwrap();
            assert_eq!(out.map(bits), [(2, 2); 4]);

            assert_eq!(bits(interval::sum(&values)), (4, 4));
            assert_eq!(bits(interval::dot(&values, &factors).unwrap()), (sign, 4));

            interval::gemm(
                MatrixView::from_row_major(&values, 2, 2).unwrap(),
                MatrixView::from_row_major(&factors, 2, 2).unwrap(),
                MatrixViewMut::from_row_major(&mut out, 2, 2).unwrap(),
            )
            .unwrap();
            assert_eq!(out.map(bits), [(sign, 2); 4]);

            assert!(interval::checked_div_into(&values, &[Interval::ZERO; 4], &mut out).is_err());
            assert!(control_matches(read_control(), altered));
        }
    };
}

check_precision!(check_f32, f32, u32);
check_precision!(check_f64, f64, u64);

#[test]
fn arithmetic_preserves_each_threads_rounding_and_flush_mode() {
    std::thread::scope(|scope| {
        for mode in 0..4 {
            scope.spawn(move || check_mode(mode));
        }
    });
}

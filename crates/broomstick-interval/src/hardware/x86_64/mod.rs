//! x86_64 MXCSR control, CPU feature dispatch, and directed-rounding interval kernels.

mod scalar;
mod simd;

use core::arch::asm;

pub(super) use scalar::{double, mul_add_double, mul_add_single, single};
pub(super) use simd::{
    elementwise_f32_avx2, elementwise_f32_avx512, elementwise_f64_avx2, elementwise_f64_avx512,
};

// Mask all SIMD FP exceptions (0x1F80), set round-toward-+inf (RC = 10 -> 2 << 13),
// and keep gradual underflow enabled (FTZ = 0, DAZ = 0).
pub(super) const UPWARD: u32 = 0x1F80 | (2 << 13);

#[inline(always)]
pub(super) fn has_avx512f() -> bool {
    #[cfg(target_feature = "avx512f")]
    {
        true
    }

    #[cfg(all(feature = "std", not(target_feature = "avx512f")))]
    {
        std::arch::is_x86_feature_detected!("avx512f")
    }

    #[cfg(all(not(feature = "std"), not(target_feature = "avx512f")))]
    {
        false
    }
}

#[inline(always)]
pub(super) fn has_avx2() -> bool {
    #[cfg(target_feature = "avx2")]
    {
        true
    }

    #[cfg(all(feature = "std", not(target_feature = "avx2")))]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }

    #[cfg(all(not(feature = "std"), not(target_feature = "avx2")))]
    {
        false
    }
}

pub(super) fn control() -> u32 {
    let mut value: u32 = 0;

    // SAFETY: reads this thread's MXCSR control register into a local stack
    // slot and acts as a compiler barrier across the control-word read.
    unsafe {
        asm!(
            "stmxcsr [{ptr}]",
            ptr = in(reg) &mut value,
            options(nostack, preserves_flags)
        );
    }

    value
}

pub(super) fn set_control(value: u32) {
    // SAFETY: updates only this thread's MXCSR rounding/FTZ/DAZ control bits
    // (with traps masked when entering UPWARD or restoring the saved word).
    unsafe {
        asm!(
            "ldmxcsr [{ptr}]",
            ptr = in(reg) &value,
            options(nostack, preserves_flags)
        );
    }
}

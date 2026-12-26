//! `aarch64` SVE / SVE2 scalable-vector kernels matching [`super::portable`] bit-for-bit.
//!
//! Uses predicated SVE loops (`whilelt`, `ld1d`/`ld1w`, `st1d`/`st1w`) that adapt
//! automatically to any hardware SVE vector length (128-bit to 2048-bit) with no
//! scalar remainder loop. Under `std`, dispatched dynamically when
//! `is_aarch64_feature_detected!("sve")` is true; under `#![no_std]`, enabled
//! when compiled with `-C target-feature=+sve`.
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::asm;

use super::{F32_EXP_MASK, F64_EXP_MASK};

#[inline(always)]
pub(crate) fn has_sve() -> bool {
    #[cfg(target_feature = "sve")]
    {
        true
    }

    #[cfg(all(feature = "std", not(target_feature = "sve")))]
    {
        std::arch::is_aarch64_feature_detected!("sve")
    }

    #[cfg(all(not(feature = "std"), not(target_feature = "sve")))]
    {
        false
    }
}

/// Elementwise `dst[i] = src[i] * scale` or `src[i] / scale` using SVE `f64` lanes.
///
/// # Safety
///
/// Caller must guarantee AArch64 SVE is supported by the executing CPU and
/// `src.len() == dst.len()`.
#[target_feature(enable = "sve")]
pub(crate) unsafe fn linear_scale_f64(src: &[f64], dst: &mut [f64], scale: f64, divide: bool) {
    assert_eq!(src.len(), dst.len());

    let n = src.len();
    let i: usize = 0;

    if divide {
        // SAFETY: `src` and `dst` have length `n`; `whilelt p0.d, i, n` masks all active lanes
        // strictly within `0..n`, and SVE support is guaranteed by the caller.
        unsafe {
            asm!(
                "mov z1.d, {scale}",
                "2:",
                "whilelt p0.d, {i}, {n}",
                "b.none 3f",
                "ld1d {{z0.d}}, p0/z, [{src}, {i}, lsl #3]",
                "fdiv z0.d, p0/m, z0.d, z1.d",
                "st1d {{z0.d}}, p0, [{dst}, {i}, lsl #3]",
                "incd {i}",
                "b 2b",
                "3:",
                i = inout(reg) i => _,
                n = in(reg) n,
                src = in(reg) src.as_ptr(),
                dst = in(reg) dst.as_mut_ptr(),
                scale = in(reg) scale.to_bits(),
                out("z0") _,
                out("z1") _,
                out("p0") _,
                options(nostack),
            );
        }
    } else {
        // SAFETY: Same bounds and SVE precondition as above.
        unsafe {
            asm!(
                "mov z1.d, {scale}",
                "2:",
                "whilelt p0.d, {i}, {n}",
                "b.none 3f",
                "ld1d {{z0.d}}, p0/z, [{src}, {i}, lsl #3]",
                "fmul z0.d, p0/m, z0.d, z1.d",
                "st1d {{z0.d}}, p0, [{dst}, {i}, lsl #3]",
                "incd {i}",
                "b 2b",
                "3:",
                i = inout(reg) i => _,
                n = in(reg) n,
                src = in(reg) src.as_ptr(),
                dst = in(reg) dst.as_mut_ptr(),
                scale = in(reg) scale.to_bits(),
                out("z0") _,
                out("z1") _,
                out("p0") _,
                options(nostack),
            );
        }
    }
}

/// Elementwise `dst[i] = (src[i] as f64 * scale) as f32` or `/ scale` using widened SVE `f64` lanes.
///
/// # Safety
///
/// Caller must guarantee AArch64 SVE is supported and `src.len() == dst.len()`.
#[target_feature(enable = "sve")]
pub(crate) unsafe fn linear_scale_f32(src: &[f32], dst: &mut [f32], scale: f64, divide: bool) {
    assert_eq!(src.len(), dst.len());

    let n = src.len();
    let i: usize = 0;

    if divide {
        // SAFETY: `ld1w {z0.d}` / `st1w {z0.d}` load/store `VL/64` `f32` elements strictly
        // masked by `whilelt p0.d, i, n`, widening to `f64` via `fcvt` for exact portable parity.
        unsafe {
            asm!(
                "mov z1.d, {scale}",
                "2:",
                "whilelt p0.d, {i}, {n}",
                "b.none 3f",
                "ld1w {{z0.d}}, p0/z, [{src}, {i}, lsl #2]",
                "fcvt z0.d, p0/m, z0.s",
                "fdiv z0.d, p0/m, z0.d, z1.d",
                "fcvt z0.s, p0/m, z0.d",
                "st1w {{z0.d}}, p0, [{dst}, {i}, lsl #2]",
                "incd {i}",
                "b 2b",
                "3:",
                i = inout(reg) i => _,
                n = in(reg) n,
                src = in(reg) src.as_ptr(),
                dst = in(reg) dst.as_mut_ptr(),
                scale = in(reg) scale.to_bits(),
                out("z0") _,
                out("z1") _,
                out("p0") _,
                options(nostack),
            );
        }
    } else {
        // SAFETY: Same bounds and SVE precondition as above.
        unsafe {
            asm!(
                "mov z1.d, {scale}",
                "2:",
                "whilelt p0.d, {i}, {n}",
                "b.none 3f",
                "ld1w {{z0.d}}, p0/z, [{src}, {i}, lsl #2]",
                "fcvt z0.d, p0/m, z0.s",
                "fmul z0.d, p0/m, z0.d, z1.d",
                "fcvt z0.s, p0/m, z0.d",
                "st1w {{z0.d}}, p0, [{dst}, {i}, lsl #2]",
                "incd {i}",
                "b 2b",
                "3:",
                i = inout(reg) i => _,
                n = in(reg) n,
                src = in(reg) src.as_ptr(),
                dst = in(reg) dst.as_mut_ptr(),
                scale = in(reg) scale.to_bits(),
                out("z0") _,
                out("z1") _,
                out("p0") _,
                options(nostack),
            );
        }
    }
}

/// Elementwise affine or inverse-affine transform in SVE `f64` lanes matching portable rounding.
///
/// # Safety
///
/// Caller must guarantee AArch64 SVE is supported and `src.len() == dst.len()`.
#[target_feature(enable = "sve")]
pub(crate) unsafe fn affine_f64(
    src: &[f64],
    dst: &mut [f64],
    scale: f64,
    offset: f64,
    inverse: bool,
) {
    assert_eq!(src.len(), dst.len());

    let n = src.len();
    let i: usize = 0;

    if inverse {
        if scale == 1.0 {
            // SAFETY: Predicated `whilelt p0.d, i, n` guards every load and store inside `0..n`.
            unsafe {
                asm!(
                    "mov z2.d, {offset}",
                    "2:",
                    "whilelt p0.d, {i}, {n}",
                    "b.none 3f",
                    "ld1d {{z0.d}}, p0/z, [{src}, {i}, lsl #3]",
                    "fsub z0.d, p0/m, z0.d, z2.d",
                    "st1d {{z0.d}}, p0, [{dst}, {i}, lsl #3]",
                    "incd {i}",
                    "b 2b",
                    "3:",
                    i = inout(reg) i => _,
                    n = in(reg) n,
                    src = in(reg) src.as_ptr(),
                    dst = in(reg) dst.as_mut_ptr(),
                    offset = in(reg) offset.to_bits(),
                    out("z0") _,
                    out("z2") _,
                    out("p0") _,
                    options(nostack),
                );
            }
        } else {
            // SAFETY: Predicated `whilelt p0.d, i, n` guards every load and store inside `0..n`.
            unsafe {
                asm!(
                    "mov z1.d, {scale}",
                    "mov z2.d, {offset}",
                    "2:",
                    "whilelt p0.d, {i}, {n}",
                    "b.none 3f",
                    "ld1d {{z0.d}}, p0/z, [{src}, {i}, lsl #3]",
                    "fsub z0.d, p0/m, z0.d, z2.d",
                    "fdiv z0.d, p0/m, z0.d, z1.d",
                    "st1d {{z0.d}}, p0, [{dst}, {i}, lsl #3]",
                    "incd {i}",
                    "b 2b",
                    "3:",
                    i = inout(reg) i => _,
                    n = in(reg) n,
                    src = in(reg) src.as_ptr(),
                    dst = in(reg) dst.as_mut_ptr(),
                    scale = in(reg) scale.to_bits(),
                    offset = in(reg) offset.to_bits(),
                    out("z0") _,
                    out("z1") _,
                    out("z2") _,
                    out("p0") _,
                    options(nostack),
                );
            }
        }
    } else if scale == 1.0 {
        // SAFETY: Predicated `whilelt p0.d, i, n` guards every load and store inside `0..n`.
        unsafe {
            asm!(
                "mov z2.d, {offset}",
                "2:",
                "whilelt p0.d, {i}, {n}",
                "b.none 3f",
                "ld1d {{z0.d}}, p0/z, [{src}, {i}, lsl #3]",
                "fadd z0.d, p0/m, z0.d, z2.d",
                "st1d {{z0.d}}, p0, [{dst}, {i}, lsl #3]",
                "incd {i}",
                "b 2b",
                "3:",
                i = inout(reg) i => _,
                n = in(reg) n,
                src = in(reg) src.as_ptr(),
                dst = in(reg) dst.as_mut_ptr(),
                offset = in(reg) offset.to_bits(),
                out("z0") _,
                out("z2") _,
                out("p0") _,
                options(nostack),
            );
        }
    } else {
        // SAFETY: Separate `fmul` + `fadd` matches portable `s * scale + offset` bit-for-bit.
        unsafe {
            asm!(
                "mov z1.d, {scale}",
                "mov z2.d, {offset}",
                "2:",
                "whilelt p0.d, {i}, {n}",
                "b.none 3f",
                "ld1d {{z0.d}}, p0/z, [{src}, {i}, lsl #3]",
                "fmul z0.d, p0/m, z0.d, z1.d",
                "fadd z0.d, p0/m, z0.d, z2.d",
                "st1d {{z0.d}}, p0, [{dst}, {i}, lsl #3]",
                "incd {i}",
                "b 2b",
                "3:",
                i = inout(reg) i => _,
                n = in(reg) n,
                src = in(reg) src.as_ptr(),
                dst = in(reg) dst.as_mut_ptr(),
                scale = in(reg) scale.to_bits(),
                offset = in(reg) offset.to_bits(),
                out("z0") _,
                out("z1") _,
                out("z2") _,
                out("p0") _,
                options(nostack),
            );
        }
    }
}

/// Elementwise affine or inverse-affine transform on `f32` slices widened to SVE `f64` lanes.
///
/// # Safety
///
/// Caller must guarantee AArch64 SVE is supported and `src.len() == dst.len()`.
#[target_feature(enable = "sve")]
pub(crate) unsafe fn affine_f32(
    src: &[f32],
    dst: &mut [f32],
    scale: f64,
    offset: f64,
    inverse: bool,
) {
    assert_eq!(src.len(), dst.len());

    let n = src.len();
    let i: usize = 0;

    if inverse {
        if scale == 1.0 {
            // SAFETY: Predicated `whilelt p0.d, i, n` guards every load and store inside `0..n`.
            unsafe {
                asm!(
                    "mov z2.d, {offset}",
                    "2:",
                    "whilelt p0.d, {i}, {n}",
                    "b.none 3f",
                    "ld1w {{z0.d}}, p0/z, [{src}, {i}, lsl #2]",
                    "fcvt z0.d, p0/m, z0.s",
                    "fsub z0.d, p0/m, z0.d, z2.d",
                    "fcvt z0.s, p0/m, z0.d",
                    "st1w {{z0.d}}, p0, [{dst}, {i}, lsl #2]",
                    "incd {i}",
                    "b 2b",
                    "3:",
                    i = inout(reg) i => _,
                    n = in(reg) n,
                    src = in(reg) src.as_ptr(),
                    dst = in(reg) dst.as_mut_ptr(),
                    offset = in(reg) offset.to_bits(),
                    out("z0") _,
                    out("z2") _,
                    out("p0") _,
                    options(nostack),
                );
            }
        } else {
            // SAFETY: Predicated `whilelt p0.d, i, n` guards every load and store inside `0..n`.
            unsafe {
                asm!(
                    "mov z1.d, {scale}",
                    "mov z2.d, {offset}",
                    "2:",
                    "whilelt p0.d, {i}, {n}",
                    "b.none 3f",
                    "ld1w {{z0.d}}, p0/z, [{src}, {i}, lsl #2]",
                    "fcvt z0.d, p0/m, z0.s",
                    "fsub z0.d, p0/m, z0.d, z2.d",
                    "fdiv z0.d, p0/m, z0.d, z1.d",
                    "fcvt z0.s, p0/m, z0.d",
                    "st1w {{z0.d}}, p0, [{dst}, {i}, lsl #2]",
                    "incd {i}",
                    "b 2b",
                    "3:",
                    i = inout(reg) i => _,
                    n = in(reg) n,
                    src = in(reg) src.as_ptr(),
                    dst = in(reg) dst.as_mut_ptr(),
                    scale = in(reg) scale.to_bits(),
                    offset = in(reg) offset.to_bits(),
                    out("z0") _,
                    out("z1") _,
                    out("z2") _,
                    out("p0") _,
                    options(nostack),
                );
            }
        }
    } else if scale == 1.0 {
        // SAFETY: Predicated `whilelt p0.d, i, n` guards every load and store inside `0..n`.
        unsafe {
            asm!(
                "mov z2.d, {offset}",
                "2:",
                "whilelt p0.d, {i}, {n}",
                "b.none 3f",
                "ld1w {{z0.d}}, p0/z, [{src}, {i}, lsl #2]",
                "fcvt z0.d, p0/m, z0.s",
                "fadd z0.d, p0/m, z0.d, z2.d",
                "fcvt z0.s, p0/m, z0.d",
                "st1w {{z0.d}}, p0, [{dst}, {i}, lsl #2]",
                "incd {i}",
                "b 2b",
                "3:",
                i = inout(reg) i => _,
                n = in(reg) n,
                src = in(reg) src.as_ptr(),
                dst = in(reg) dst.as_mut_ptr(),
                offset = in(reg) offset.to_bits(),
                out("z0") _,
                out("z2") _,
                out("p0") _,
                options(nostack),
            );
        }
    } else {
        // SAFETY: Separate `fmul` + `fadd` in widened `f64` matches portable rounding bit-for-bit.
        unsafe {
            asm!(
                "mov z1.d, {scale}",
                "mov z2.d, {offset}",
                "2:",
                "whilelt p0.d, {i}, {n}",
                "b.none 3f",
                "ld1w {{z0.d}}, p0/z, [{src}, {i}, lsl #2]",
                "fcvt z0.d, p0/m, z0.s",
                "fmul z0.d, p0/m, z0.d, z1.d",
                "fadd z0.d, p0/m, z0.d, z2.d",
                "fcvt z0.s, p0/m, z0.d",
                "st1w {{z0.d}}, p0, [{dst}, {i}, lsl #2]",
                "incd {i}",
                "b 2b",
                "3:",
                i = inout(reg) i => _,
                n = in(reg) n,
                src = in(reg) src.as_ptr(),
                dst = in(reg) dst.as_mut_ptr(),
                scale = in(reg) scale.to_bits(),
                offset = in(reg) offset.to_bits(),
                out("z0") _,
                out("z1") _,
                out("z2") _,
                out("p0") _,
                options(nostack),
            );
        }
    }
}

/// Elementwise `y[i] += a * x[i]` in SVE `f64` lanes (separate multiply + add).
///
/// # Safety
///
/// Caller must guarantee AArch64 SVE is supported and `x.len() == y.len()`.
#[target_feature(enable = "sve")]
pub(crate) unsafe fn axpy_f64(a: f64, x: &[f64], y: &mut [f64]) {
    assert_eq!(x.len(), y.len());

    let n = x.len();
    let i: usize = 0;

    // SAFETY: Predicated `whilelt p0.d, i, n` guards every load and store inside `0..n`.
    unsafe {
        asm!(
            "mov z2.d, {a}",
            "2:",
            "whilelt p0.d, {i}, {n}",
            "b.none 3f",
            "ld1d {{z0.d}}, p0/z, [{x}, {i}, lsl #3]",
            "ld1d {{z1.d}}, p0/z, [{y}, {i}, lsl #3]",
            "fmul z0.d, p0/m, z0.d, z2.d",
            "fadd z1.d, p0/m, z1.d, z0.d",
            "st1d {{z1.d}}, p0, [{y}, {i}, lsl #3]",
            "incd {i}",
            "b 2b",
            "3:",
            i = inout(reg) i => _,
            n = in(reg) n,
            x = in(reg) x.as_ptr(),
            y = in(reg) y.as_mut_ptr(),
            a = in(reg) a.to_bits(),
            out("z0") _,
            out("z1") _,
            out("z2") _,
            out("p0") _,
            options(nostack),
        );
    }
}

/// Elementwise `y[i] += a * x[i]` in SVE `f32` lanes (separate multiply + add).
///
/// # Safety
///
/// Caller must guarantee AArch64 SVE is supported and `x.len() == y.len()`.
#[target_feature(enable = "sve")]
pub(crate) unsafe fn axpy_f32(a: f32, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), y.len());

    let n = x.len();
    let i: usize = 0;

    // SAFETY: Predicated `whilelt p0.s, i, n` guards every load and store inside `0..n`.
    unsafe {
        asm!(
            "mov z2.s, {a:w}",
            "2:",
            "whilelt p0.s, {i}, {n}",
            "b.none 3f",
            "ld1w {{z0.s}}, p0/z, [{x}, {i}, lsl #2]",
            "ld1w {{z1.s}}, p0/z, [{y}, {i}, lsl #2]",
            "fmul z0.s, p0/m, z0.s, z2.s",
            "fadd z1.s, p0/m, z1.s, z0.s",
            "st1w {{z1.s}}, p0, [{y}, {i}, lsl #2]",
            "incw {i}",
            "b 2b",
            "3:",
            i = inout(reg) i => _,
            n = in(reg) n,
            x = in(reg) x.as_ptr(),
            y = in(reg) y.as_mut_ptr(),
            a = in(reg) a.to_bits(),
            out("z0") _,
            out("z1") _,
            out("z2") _,
            out("p0") _,
            options(nostack),
        );
    }
}

/// Elementwise `dst[i] = a * x[i] + b * y[i]` in SVE `f64` lanes.
///
/// # Safety
///
/// Caller must guarantee AArch64 SVE is supported and all slices have equal length.
#[target_feature(enable = "sve")]
pub(crate) unsafe fn axpby_f64(a: f64, x: &[f64], b: f64, y: &[f64], dst: &mut [f64]) {
    assert_eq!(x.len(), y.len());
    assert_eq!(x.len(), dst.len());

    let n = x.len();
    let i: usize = 0;

    // SAFETY: Predicated `whilelt p0.d, i, n` guards every load and store inside `0..n`.
    unsafe {
        asm!(
            "mov z2.d, {a}",
            "mov z3.d, {b}",
            "2:",
            "whilelt p0.d, {i}, {n}",
            "b.none 3f",
            "ld1d {{z0.d}}, p0/z, [{x}, {i}, lsl #3]",
            "ld1d {{z1.d}}, p0/z, [{y}, {i}, lsl #3]",
            "fmul z0.d, p0/m, z0.d, z2.d",
            "fmul z1.d, p0/m, z1.d, z3.d",
            "fadd z0.d, p0/m, z0.d, z1.d",
            "st1d {{z0.d}}, p0, [{dst}, {i}, lsl #3]",
            "incd {i}",
            "b 2b",
            "3:",
            i = inout(reg) i => _,
            n = in(reg) n,
            x = in(reg) x.as_ptr(),
            y = in(reg) y.as_ptr(),
            dst = in(reg) dst.as_mut_ptr(),
            a = in(reg) a.to_bits(),
            b = in(reg) b.to_bits(),
            out("z0") _,
            out("z1") _,
            out("z2") _,
            out("z3") _,
            out("p0") _,
            options(nostack),
        );
    }
}

/// Elementwise `dst[i] = a * x[i] + b * y[i]` in SVE `f32` lanes.
///
/// # Safety
///
/// Caller must guarantee AArch64 SVE is supported and all slices have equal length.
#[target_feature(enable = "sve")]
pub(crate) unsafe fn axpby_f32(a: f32, x: &[f32], b: f32, y: &[f32], dst: &mut [f32]) {
    assert_eq!(x.len(), y.len());
    assert_eq!(x.len(), dst.len());

    let n = x.len();
    let i: usize = 0;

    // SAFETY: Predicated `whilelt p0.s, i, n` guards every load and store inside `0..n`.
    unsafe {
        asm!(
            "mov z2.s, {a:w}",
            "mov z3.s, {b:w}",
            "2:",
            "whilelt p0.s, {i}, {n}",
            "b.none 3f",
            "ld1w {{z0.s}}, p0/z, [{x}, {i}, lsl #2]",
            "ld1w {{z1.s}}, p0/z, [{y}, {i}, lsl #2]",
            "fmul z0.s, p0/m, z0.s, z2.s",
            "fmul z1.s, p0/m, z1.s, z3.s",
            "fadd z0.s, p0/m, z0.s, z1.s",
            "st1w {{z0.s}}, p0, [{dst}, {i}, lsl #2]",
            "incw {i}",
            "b 2b",
            "3:",
            i = inout(reg) i => _,
            n = in(reg) n,
            x = in(reg) x.as_ptr(),
            y = in(reg) y.as_ptr(),
            dst = in(reg) dst.as_mut_ptr(),
            a = in(reg) a.to_bits(),
            b = in(reg) b.to_bits(),
            out("z0") _,
            out("z1") _,
            out("z2") _,
            out("z3") _,
            out("p0") _,
            options(nostack),
        );
    }
}

/// Elementwise single-rounding fused multiply-add `dst[i] = a[i].mul_add(b[i], c[i])` in SVE `f64`.
///
/// # Safety
///
/// Caller must guarantee AArch64 SVE is supported and all four slices have equal length.
#[target_feature(enable = "sve")]
pub(crate) unsafe fn fma_f64(a: &[f64], b: &[f64], c: &[f64], dst: &mut [f64]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), c.len());
    assert_eq!(a.len(), dst.len());

    let n = a.len();
    let i: usize = 0;

    // SAFETY: Predicated `whilelt p0.d, i, n` guards all loads/stores inside `0..n`;
    // `fmla z2.d, p0/m, z0.d, z1.d` computes `z2 + z0 * z1` with single rounding.
    unsafe {
        asm!(
            "2:",
            "whilelt p0.d, {i}, {n}",
            "b.none 3f",
            "ld1d {{z0.d}}, p0/z, [{a}, {i}, lsl #3]",
            "ld1d {{z1.d}}, p0/z, [{b}, {i}, lsl #3]",
            "ld1d {{z2.d}}, p0/z, [{c}, {i}, lsl #3]",
            "fmla z2.d, p0/m, z0.d, z1.d",
            "st1d {{z2.d}}, p0, [{dst}, {i}, lsl #3]",
            "incd {i}",
            "b 2b",
            "3:",
            i = inout(reg) i => _,
            n = in(reg) n,
            a = in(reg) a.as_ptr(),
            b = in(reg) b.as_ptr(),
            c = in(reg) c.as_ptr(),
            dst = in(reg) dst.as_mut_ptr(),
            out("z0") _,
            out("z1") _,
            out("z2") _,
            out("p0") _,
            options(nostack),
        );
    }
}

/// Elementwise single-rounding fused multiply-add `dst[i] = a[i].mul_add(b[i], c[i])` in SVE `f32`.
///
/// # Safety
///
/// Caller must guarantee AArch64 SVE is supported and all four slices have equal length.
#[target_feature(enable = "sve")]
pub(crate) unsafe fn fma_f32(a: &[f32], b: &[f32], c: &[f32], dst: &mut [f32]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), c.len());
    assert_eq!(a.len(), dst.len());

    let n = a.len();
    let i: usize = 0;

    // SAFETY: Predicated `whilelt p0.s, i, n` guards all loads/stores inside `0..n`.
    unsafe {
        asm!(
            "2:",
            "whilelt p0.s, {i}, {n}",
            "b.none 3f",
            "ld1w {{z0.s}}, p0/z, [{a}, {i}, lsl #2]",
            "ld1w {{z1.s}}, p0/z, [{b}, {i}, lsl #2]",
            "ld1w {{z2.s}}, p0/z, [{c}, {i}, lsl #2]",
            "fmla z2.s, p0/m, z0.s, z1.s",
            "st1w {{z2.s}}, p0, [{dst}, {i}, lsl #2]",
            "incw {i}",
            "b 2b",
            "3:",
            i = inout(reg) i => _,
            n = in(reg) n,
            a = in(reg) a.as_ptr(),
            b = in(reg) b.as_ptr(),
            c = in(reg) c.as_ptr(),
            dst = in(reg) dst.as_mut_ptr(),
            out("z0") _,
            out("z1") _,
            out("z2") _,
            out("p0") _,
            options(nostack),
        );
    }
}

/// Elementwise sign-bit clear `dst[i] = |src[i]|` in SVE `f64`.
///
/// # Safety
///
/// Caller must guarantee AArch64 SVE is supported and `src.len() == dst.len()`.
#[target_feature(enable = "sve")]
pub(crate) unsafe fn abs_f64(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len());

    let n = src.len();
    let i: usize = 0;

    // SAFETY: Predicated `whilelt p0.d, i, n` guards all loads/stores inside `0..n`;
    // SVE `fabs` clears only bit 63 without altering NaN payloads.
    unsafe {
        asm!(
            "2:",
            "whilelt p0.d, {i}, {n}",
            "b.none 3f",
            "ld1d {{z0.d}}, p0/z, [{src}, {i}, lsl #3]",
            "fabs z0.d, p0/m, z0.d",
            "st1d {{z0.d}}, p0, [{dst}, {i}, lsl #3]",
            "incd {i}",
            "b 2b",
            "3:",
            i = inout(reg) i => _,
            n = in(reg) n,
            src = in(reg) src.as_ptr(),
            dst = in(reg) dst.as_mut_ptr(),
            out("z0") _,
            out("p0") _,
            options(nostack),
        );
    }
}

/// Elementwise sign-bit clear `dst[i] = |src[i]|` in SVE `f32`.
///
/// # Safety
///
/// Caller must guarantee AArch64 SVE is supported and `src.len() == dst.len()`.
#[target_feature(enable = "sve")]
pub(crate) unsafe fn abs_f32(src: &[f32], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());

    let n = src.len();
    let i: usize = 0;

    // SAFETY: Predicated `whilelt p0.s, i, n` guards all loads/stores inside `0..n`.
    unsafe {
        asm!(
            "2:",
            "whilelt p0.s, {i}, {n}",
            "b.none 3f",
            "ld1w {{z0.s}}, p0/z, [{src}, {i}, lsl #2]",
            "fabs z0.s, p0/m, z0.s",
            "st1w {{z0.s}}, p0, [{dst}, {i}, lsl #2]",
            "incw {i}",
            "b 2b",
            "3:",
            i = inout(reg) i => _,
            n = in(reg) n,
            src = in(reg) src.as_ptr(),
            dst = in(reg) dst.as_mut_ptr(),
            out("z0") _,
            out("p0") _,
            options(nostack),
        );
    }
}

/// Elementwise NaN-preserving clamp matching `if x < lo { lo } else if x > hi { hi } else { x }`.
///
/// # Safety
///
/// Caller must guarantee AArch64 SVE is supported and `src.len() == dst.len()`.
#[target_feature(enable = "sve")]
pub(crate) unsafe fn clamp_f64(src: &[f64], dst: &mut [f64], lo: f64, hi: f64) {
    assert_eq!(src.len(), dst.len());

    let n = src.len();
    let i: usize = 0;

    // SAFETY: Predicated `whilelt p0.d, i, n` guards all loads/stores inside `0..n`;
    // ordered `fcmlt`/`fcmgt` + `sel` leaves NaNs and `-0.0` untouched identically to portable.
    unsafe {
        asm!(
            "mov z1.d, {lo}",
            "mov z2.d, {hi}",
            "2:",
            "whilelt p0.d, {i}, {n}",
            "b.none 3f",
            "ld1d {{z0.d}}, p0/z, [{src}, {i}, lsl #3]",
            "fcmlt p1.d, p0/z, z0.d, z1.d",
            "sel z0.d, p1, z1.d, z0.d",
            "fcmgt p1.d, p0/z, z0.d, z2.d",
            "sel z0.d, p1, z2.d, z0.d",
            "st1d {{z0.d}}, p0, [{dst}, {i}, lsl #3]",
            "incd {i}",
            "b 2b",
            "3:",
            i = inout(reg) i => _,
            n = in(reg) n,
            src = in(reg) src.as_ptr(),
            dst = in(reg) dst.as_mut_ptr(),
            lo = in(reg) lo.to_bits(),
            hi = in(reg) hi.to_bits(),
            out("z0") _,
            out("z1") _,
            out("z2") _,
            out("p0") _,
            out("p1") _,
            options(nostack),
        );
    }
}

/// Elementwise NaN-preserving clamp on `f32` slices in SVE.
///
/// # Safety
///
/// Caller must guarantee AArch64 SVE is supported and `src.len() == dst.len()`.
#[target_feature(enable = "sve")]
pub(crate) unsafe fn clamp_f32(src: &[f32], dst: &mut [f32], lo: f32, hi: f32) {
    assert_eq!(src.len(), dst.len());

    let n = src.len();
    let i: usize = 0;

    // SAFETY: Predicated `whilelt p0.s, i, n` guards all loads/stores inside `0..n`.
    unsafe {
        asm!(
            "mov z1.s, {lo:w}",
            "mov z2.s, {hi:w}",
            "2:",
            "whilelt p0.s, {i}, {n}",
            "b.none 3f",
            "ld1w {{z0.s}}, p0/z, [{src}, {i}, lsl #2]",
            "fcmlt p1.s, p0/z, z0.s, z1.s",
            "sel z0.s, p1, z1.s, z0.s",
            "fcmgt p1.s, p0/z, z0.s, z2.s",
            "sel z0.s, p1, z2.s, z0.s",
            "st1w {{z0.s}}, p0, [{dst}, {i}, lsl #2]",
            "incw {i}",
            "b 2b",
            "3:",
            i = inout(reg) i => _,
            n = in(reg) n,
            src = in(reg) src.as_ptr(),
            dst = in(reg) dst.as_mut_ptr(),
            lo = in(reg) lo.to_bits(),
            hi = in(reg) hi.to_bits(),
            out("z0") _,
            out("z1") _,
            out("z2") _,
            out("p0") _,
            out("p1") _,
            options(nostack),
        );
    }
}

/// Bitwise exponent-mask finiteness scan over `f64` slices in SVE.
///
/// # Safety
///
/// Caller must guarantee AArch64 SVE is supported.
#[target_feature(enable = "sve")]
pub(crate) unsafe fn all_finite_f64(values: &[f64]) -> bool {
    let n = values.len();
    let i: usize = 0;
    let found_nonfinite: u64;

    // SAFETY: Predicated `whilelt p0.d, i, n` guards all loads inside `0..n`;
    // `cmpeq` sets NZCV so `b.any` exits immediately on the first Inf or NaN lane.
    unsafe {
        asm!(
            "mov z1.d, {mask}",
            "mov {found}, #0",
            "2:",
            "whilelt p0.d, {i}, {n}",
            "b.none 3f",
            "ld1d {{z0.d}}, p0/z, [{ptr}, {i}, lsl #3]",
            "and z0.d, z0.d, z1.d",
            "cmpeq p1.d, p0/z, z0.d, z1.d",
            "b.any 4f",
            "incd {i}",
            "b 2b",
            "4:",
            "mov {found}, #1",
            "3:",
            i = inout(reg) i => _,
            n = in(reg) n,
            ptr = in(reg) values.as_ptr(),
            mask = in(reg) F64_EXP_MASK,
            found = out(reg) found_nonfinite,
            out("z0") _,
            out("z1") _,
            out("p0") _,
            out("p1") _,
            options(nostack, readonly),
        );
    }

    found_nonfinite == 0
}

/// Bitwise exponent-mask finiteness scan over `f32` slices in SVE.
///
/// # Safety
///
/// Caller must guarantee AArch64 SVE is supported.
#[target_feature(enable = "sve")]
pub(crate) unsafe fn all_finite_f32(values: &[f32]) -> bool {
    let n = values.len();
    let i: usize = 0;
    let found_nonfinite: u64;

    // SAFETY: Predicated `whilelt p0.s, i, n` guards all loads inside `0..n`.
    unsafe {
        asm!(
            "mov z1.s, {mask:w}",
            "mov {found}, #0",
            "2:",
            "whilelt p0.s, {i}, {n}",
            "b.none 3f",
            "ld1w {{z0.s}}, p0/z, [{ptr}, {i}, lsl #2]",
            "and z0.s, z0.s, z1.s",
            "cmpeq p1.s, p0/z, z0.s, z1.s",
            "b.any 4f",
            "incw {i}",
            "b 2b",
            "4:",
            "mov {found}, #1",
            "3:",
            i = inout(reg) i => _,
            n = in(reg) n,
            ptr = in(reg) values.as_ptr(),
            mask = in(reg) F32_EXP_MASK,
            found = out(reg) found_nonfinite,
            out("z0") _,
            out("z1") _,
            out("p0") _,
            out("p1") _,
            options(nostack, readonly),
        );
    }

    found_nonfinite == 0
}

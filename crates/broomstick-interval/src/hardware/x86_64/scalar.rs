//! Scalar / 128-bit XMM upward-rounding interval arithmetic and `mul_add` kernels for `x86_64`.

use core::arch::asm;

use super::super::Operation;

#[inline(always)]
pub(in crate::hardware) unsafe fn mul_add_single(
    sum: [u32; 2],
    a: [u32; 2],
    b: [u32; 2],
) -> [u32; 2] {
    const SIGN: u32 = 1 << 31;

    let s_pair = u64::from(sum[0] ^ SIGN) | (u64::from(sum[1]) << 32);
    let x0_pair = u64::from(a[0] ^ SIGN) | (u64::from(a[0]) << 32);
    let x1_pair = u64::from(a[1] ^ SIGN) | (u64::from(a[1]) << 32);
    let y0_pair = u64::from(b[0]) | (u64::from(b[0]) << 32);
    let y1_pair = u64::from(b[1]) | (u64::from(b[1]) << 32);
    let out_pair: u64;

    // SAFETY: caller holds a private Batch token guaranteeing MXCSR upward
    // rounding with gradual underflow; all 6 binary32 operands are finite.
    #[cfg(target_feature = "avx")]
    unsafe {
        asm!(
            "vmovq {acc}, {s_pair}",
            "vmovq {x0}, {x0_pair}",
            "vmovq {x1}, {x1_pair}",
            "vmovq {y0}, {y0_pair}",
            "vmovq {y1}, {y1_pair}",
            "vmulps {q}, {x0}, {y1}",
            "vmulps {r}, {x1}, {y0}",
            "vmulps {s}, {x1}, {y1}",
            "vmulps {x0}, {x0}, {y0}",
            "vmaxps {x0}, {x0}, {q}",
            "vmaxps {r}, {r}, {s}",
            "vmaxps {x0}, {x0}, {r}",
            "vaddps {x0}, {x0}, {acc}",
            "vmovq {out_pair}, {x0}",
            s_pair = in(reg) s_pair,
            x0_pair = in(reg) x0_pair,
            x1_pair = in(reg) x1_pair,
            y0_pair = in(reg) y0_pair,
            y1_pair = in(reg) y1_pair,
            acc = out(xmm_reg) _,
            x0 = out(xmm_reg) _,
            x1 = out(xmm_reg) _,
            y0 = out(xmm_reg) _,
            y1 = out(xmm_reg) _,
            q = out(xmm_reg) _,
            r = out(xmm_reg) _,
            s = out(xmm_reg) _,
            out_pair = lateout(reg) out_pair,
            options(nomem, nostack, preserves_flags)
        );
    }

    // SAFETY: caller holds a private Batch token guaranteeing MXCSR upward
    // rounding with gradual underflow; all 6 binary32 operands are finite.
    #[cfg(not(target_feature = "avx"))]
    unsafe {
        asm!(
            "movq {acc}, {s_pair}",
            "movq {x0}, {x0_pair}",
            "movq {x1}, {x1_pair}",
            "movq {y0}, {y0_pair}",
            "movq {y1}, {y1_pair}",
            "movaps {q}, {x0}",
            "mulps {q}, {y1}",
            "movaps {r}, {x1}",
            "mulps {r}, {y0}",
            "movaps {s}, {x1}",
            "mulps {s}, {y1}",
            "mulps {x0}, {y0}",
            "maxps {x0}, {q}",
            "maxps {r}, {s}",
            "maxps {x0}, {r}",
            "addps {x0}, {acc}",
            "movq {out_pair}, {x0}",
            s_pair = in(reg) s_pair,
            x0_pair = in(reg) x0_pair,
            x1_pair = in(reg) x1_pair,
            y0_pair = in(reg) y0_pair,
            y1_pair = in(reg) y1_pair,
            acc = out(xmm_reg) _,
            x0 = out(xmm_reg) _,
            x1 = out(xmm_reg) _,
            y0 = out(xmm_reg) _,
            y1 = out(xmm_reg) _,
            q = out(xmm_reg) _,
            r = out(xmm_reg) _,
            s = out(xmm_reg) _,
            out_pair = lateout(reg) out_pair,
            options(nomem, nostack, preserves_flags)
        );
    }

    [out_pair as u32, (out_pair >> 32) as u32]
}

#[inline(always)]
pub(in crate::hardware) unsafe fn mul_add_double(
    sum: [u64; 2],
    a: [u64; 2],
    b: [u64; 2],
) -> [u64; 2] {
    const SIGN: u64 = 1 << 63;

    let s0_neg = sum[0] ^ SIGN;
    let s1 = sum[1];
    let a0_neg = a[0] ^ SIGN;
    let a0 = a[0];
    let a1_neg = a[1] ^ SIGN;
    let a1 = a[1];
    let b0 = b[0];
    let b1 = b[1];
    let lo: u64;
    let hi: u64;

    // SAFETY: caller holds a private Batch token guaranteeing MXCSR upward
    // rounding with gradual underflow; all 6 binary64 operands are finite.
    #[cfg(target_feature = "avx")]
    unsafe {
        asm!(
            "vmovq {acc}, {s0_neg}",
            "vmovq {q}, {s1}",
            "vpunpcklqdq {acc}, {acc}, {q}",
            "vmovq {x0}, {a0_neg}",
            "vmovq {q}, {a0}",
            "vpunpcklqdq {x0}, {x0}, {q}",
            "vmovq {x1}, {a1_neg}",
            "vmovq {q}, {a1}",
            "vpunpcklqdq {x1}, {x1}, {q}",
            "vmovq {y0}, {b0}",
            "vpunpcklqdq {y0}, {y0}, {y0}",
            "vmovq {y1}, {b1}",
            "vpunpcklqdq {y1}, {y1}, {y1}",
            "vmulpd {q}, {x0}, {y1}",
            "vmulpd {r}, {x1}, {y0}",
            "vmulpd {s}, {x1}, {y1}",
            "vmulpd {x0}, {x0}, {y0}",
            "vmaxpd {x0}, {x0}, {q}",
            "vmaxpd {r}, {r}, {s}",
            "vmaxpd {x0}, {x0}, {r}",
            "vaddpd {x0}, {x0}, {acc}",
            "vmovq {lo}, {x0}",
            "vunpckhpd {x0}, {x0}, {x0}",
            "vmovq {hi}, {x0}",
            s0_neg = in(reg) s0_neg,
            s1 = in(reg) s1,
            a0_neg = in(reg) a0_neg,
            a0 = in(reg) a0,
            a1_neg = in(reg) a1_neg,
            a1 = in(reg) a1,
            b0 = in(reg) b0,
            b1 = in(reg) b1,
            acc = out(xmm_reg) _,
            x0 = out(xmm_reg) _,
            x1 = out(xmm_reg) _,
            y0 = out(xmm_reg) _,
            y1 = out(xmm_reg) _,
            q = out(xmm_reg) _,
            r = out(xmm_reg) _,
            s = out(xmm_reg) _,
            lo = lateout(reg) lo,
            hi = lateout(reg) hi,
            options(nomem, nostack, preserves_flags)
        );
    }

    // SAFETY: caller holds a private Batch token guaranteeing MXCSR upward
    // rounding with gradual underflow; all 6 binary64 operands are finite.
    #[cfg(not(target_feature = "avx"))]
    unsafe {
        asm!(
            "movq {acc}, {s0_neg}",
            "movq {q}, {s1}",
            "punpcklqdq {acc}, {q}",
            "movq {x0}, {a0_neg}",
            "movq {q}, {a0}",
            "punpcklqdq {x0}, {q}",
            "movq {x1}, {a1_neg}",
            "movq {q}, {a1}",
            "punpcklqdq {x1}, {q}",
            "movq {y0}, {b0}",
            "punpcklqdq {y0}, {y0}",
            "movq {y1}, {b1}",
            "punpcklqdq {y1}, {y1}",
            "movapd {q}, {x0}",
            "mulpd {q}, {y1}",
            "movapd {r}, {x1}",
            "mulpd {r}, {y0}",
            "movapd {s}, {x1}",
            "mulpd {s}, {y1}",
            "mulpd {x0}, {y0}",
            "maxpd {x0}, {q}",
            "maxpd {r}, {s}",
            "maxpd {x0}, {r}",
            "addpd {x0}, {acc}",
            "movq {lo}, {x0}",
            "unpckhpd {x0}, {x0}",
            "movq {hi}, {x0}",
            s0_neg = in(reg) s0_neg,
            s1 = in(reg) s1,
            a0_neg = in(reg) a0_neg,
            a0 = in(reg) a0,
            a1_neg = in(reg) a1_neg,
            a1 = in(reg) a1,
            b0 = in(reg) b0,
            b1 = in(reg) b1,
            acc = out(xmm_reg) _,
            x0 = out(xmm_reg) _,
            x1 = out(xmm_reg) _,
            y0 = out(xmm_reg) _,
            y1 = out(xmm_reg) _,
            q = out(xmm_reg) _,
            r = out(xmm_reg) _,
            s = out(xmm_reg) _,
            lo = lateout(reg) lo,
            hi = lateout(reg) hi,
            options(nomem, nostack, preserves_flags)
        );
    }

    [lo, hi]
}

// Every math block returns opaque INTEGER registers so LLVM never sees a
// floating result-to-bits cast that it could fold or hoist under default RNE
// assumptions (especially under FTZ/DAZ and link-time optimization).
#[inline(always)]
pub(in crate::hardware) unsafe fn single(a: [u32; 2], b: [u32; 2], op: Operation) -> [u32; 2] {
    const SIGN: u32 = 1 << 31;

    let out_pair: u64;

    match op {
        Operation::Add | Operation::Sub => {
            let x_pair = u64::from(a[0] ^ SIGN) | (u64::from(a[1]) << 32);
            let y_pair = match op {
                Operation::Sub => u64::from(b[1]) | (u64::from(b[0] ^ SIGN) << 32),
                _ => u64::from(b[0] ^ SIGN) | (u64::from(b[1]) << 32),
            };

            // SAFETY: caller holds a private Batch token guaranteeing MXCSR
            // upward rounding with gradual underflow; operands are finite binary32
            // encodings, and SSE2 is baseline on x86_64.
            unsafe {
                asm!(
                    "movq {x}, {x_pair}",
                    "movq {y}, {y_pair}",
                    "addps {x}, {y}",
                    "movq {out_pair}, {x}",
                    x_pair = in(reg) x_pair,
                    y_pair = in(reg) y_pair,
                    x = out(xmm_reg) _,
                    y = out(xmm_reg) _,
                    out_pair = lateout(reg) out_pair,
                    options(nomem, nostack, preserves_flags)
                );
            }
        }
        Operation::Mul | Operation::Div => {
            let x0_pair = u64::from(a[0] ^ SIGN) | (u64::from(a[0]) << 32);
            let x1_pair = u64::from(a[1] ^ SIGN) | (u64::from(a[1]) << 32);
            let y0_pair = u64::from(b[0]) | (u64::from(b[0]) << 32);
            let y1_pair = u64::from(b[1]) | (u64::from(b[1]) << 32);

            macro_rules! corners_ps {
                ($op:literal) => {
                    // SAFETY: caller holds a private Batch token guaranteeing
                    // MXCSR upward rounding with gradual underflow; operands are
                    // finite binary32 encodings (divisor excludes zero for Div).
                    // `punpcklqdq` broadcasts divisor lanes into lanes 2..=3 so
                    // `divps` never produces 0.0/0.0 in unused upper lanes.
                    unsafe {
                        asm!(
                            "movq {x0}, {x0_pair}",
                            "movq {x1}, {x1_pair}",
                            "movq {y0}, {y0_pair}",
                            "punpcklqdq {y0}, {y0}",
                            "movq {y1}, {y1_pair}",
                            "punpcklqdq {y1}, {y1}",
                            "movaps {q}, {x0}",
                            concat!($op, " {q}, {y1}"),
                            "movaps {r}, {x1}",
                            concat!($op, " {r}, {y0}"),
                            "movaps {s}, {x1}",
                            concat!($op, " {s}, {y1}"),
                            concat!($op, " {x0}, {y0}"),
                            "maxps {x0}, {q}",
                            "maxps {r}, {s}",
                            "maxps {x0}, {r}",
                            "movq {out_pair}, {x0}",
                            x0_pair = in(reg) x0_pair,
                            x1_pair = in(reg) x1_pair,
                            y0_pair = in(reg) y0_pair,
                            y1_pair = in(reg) y1_pair,
                            x0 = out(xmm_reg) _,
                            x1 = out(xmm_reg) _,
                            y0 = out(xmm_reg) _,
                            y1 = out(xmm_reg) _,
                            q = out(xmm_reg) _,
                            r = out(xmm_reg) _,
                            s = out(xmm_reg) _,
                            out_pair = lateout(reg) out_pair,
                            options(nomem, nostack, preserves_flags)
                        );
                    }
                };
            }

            match op {
                Operation::Mul => corners_ps!("mulps"),
                _ => corners_ps!("divps"),
            }
        }
    }

    [out_pair as u32, (out_pair >> 32) as u32]
}

#[inline(always)]
pub(in crate::hardware) unsafe fn double(a: [u64; 2], b: [u64; 2], op: Operation) -> [u64; 2] {
    const SIGN: u64 = 1 << 63;

    let lo: u64;
    let hi: u64;

    match op {
        Operation::Add | Operation::Sub => {
            let x0 = a[0] ^ SIGN;
            let x1 = a[1];
            let (y0, y1) = match op {
                Operation::Sub => (b[1], b[0] ^ SIGN),
                _ => (b[0] ^ SIGN, b[1]),
            };

            // SAFETY: caller holds a private Batch token guaranteeing MXCSR
            // upward rounding with gradual underflow; operands are finite binary64
            // encodings, and SSE2 is baseline on x86_64.
            unsafe {
                asm!(
                    "movq {x}, {x0}",
                    "movq {t}, {x1}",
                    "punpcklqdq {x}, {t}",
                    "movq {y}, {y0}",
                    "movq {t}, {y1}",
                    "punpcklqdq {y}, {t}",
                    "addpd {x}, {y}",
                    "movq {lo}, {x}",
                    "unpckhpd {x}, {x}",
                    "movq {hi}, {x}",
                    x0 = in(reg) x0,
                    x1 = in(reg) x1,
                    y0 = in(reg) y0,
                    y1 = in(reg) y1,
                    x = out(xmm_reg) _,
                    y = out(xmm_reg) _,
                    t = out(xmm_reg) _,
                    lo = lateout(reg) lo,
                    hi = lateout(reg) hi,
                    options(nomem, nostack, preserves_flags)
                );
            }
        }
        Operation::Mul | Operation::Div => {
            let a0_neg = a[0] ^ SIGN;
            let a0 = a[0];
            let a1_neg = a[1] ^ SIGN;
            let a1 = a[1];
            let b0 = b[0];
            let b1 = b[1];

            macro_rules! corners_pd {
                ($op:literal) => {
                    // SAFETY: caller holds a private Batch token guaranteeing
                    // MXCSR upward rounding with gradual underflow; operands are
                    // finite binary64 encodings (divisor excludes zero for Div).
                    unsafe {
                        asm!(
                            "movq {x0}, {a0_neg}",
                            "movq {q}, {a0}",
                            "punpcklqdq {x0}, {q}",
                            "movq {x1}, {a1_neg}",
                            "movq {q}, {a1}",
                            "punpcklqdq {x1}, {q}",
                            "movq {y0}, {b0}",
                            "punpcklqdq {y0}, {y0}",
                            "movq {y1}, {b1}",
                            "punpcklqdq {y1}, {y1}",
                            "movapd {q}, {x0}",
                            concat!($op, " {q}, {y1}"),
                            "movapd {r}, {x1}",
                            concat!($op, " {r}, {y0}"),
                            "movapd {s}, {x1}",
                            concat!($op, " {s}, {y1}"),
                            concat!($op, " {x0}, {y0}"),
                            "maxpd {x0}, {q}",
                            "maxpd {r}, {s}",
                            "maxpd {x0}, {r}",
                            "movq {lo}, {x0}",
                            "unpckhpd {x0}, {x0}",
                            "movq {hi}, {x0}",
                            a0_neg = in(reg) a0_neg,
                            a0 = in(reg) a0,
                            a1_neg = in(reg) a1_neg,
                            a1 = in(reg) a1,
                            b0 = in(reg) b0,
                            b1 = in(reg) b1,
                            x0 = out(xmm_reg) _,
                            x1 = out(xmm_reg) _,
                            y0 = out(xmm_reg) _,
                            y1 = out(xmm_reg) _,
                            q = out(xmm_reg) _,
                            r = out(xmm_reg) _,
                            s = out(xmm_reg) _,
                            lo = lateout(reg) lo,
                            hi = lateout(reg) hi,
                            options(nomem, nostack, preserves_flags)
                        );
                    }
                };
            }

            match op {
                Operation::Mul => corners_pd!("mulpd"),
                _ => corners_pd!("divpd"),
            }
        }
    }

    [lo, hi]
}

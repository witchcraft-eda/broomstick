//! AArch64 NEON directed-rounding interval kernels and FPCR control.

use core::arch::{aarch64::*, asm};

use super::Operation;

pub(super) const UPWARD: u64 = 1 << 22;

pub(super) fn control() -> u64 {
    let value;

    // SAFETY: reading FPCR has no memory or architectural side effects and
    // acts as a compiler barrier across the control-word read.
    unsafe {
        asm!("mrs {v}, fpcr", v = out(reg) value, options(nostack, preserves_flags));
    }

    value
}

pub(super) fn set_control(value: u64) {
    // SAFETY: updates only this thread's FPCR rounding/FTZ control bits
    // (with traps masked when entering UPWARD or restoring the saved word).
    unsafe {
        asm!("msr fpcr, {v}", v = in(reg) value, options(nostack, preserves_flags));
    }
}

// Every math block returns opaque INTEGER registers. LLVM never sees a
// floating result-to-bits cast that it could turn back into FP comparisons
// outside the scope (especially under FTZ and link-time optimization).
macro_rules! arithmetic {
    (
        $name:ident,
        $u:ty,
        $load:ident,
        $to:ident,
        $sign:expr,
        $add:literal,
        $mul:literal,
        $div:literal,
        $max:literal,
        $lo:literal,
        $hi:literal
    ) => {
        #[inline(always)]
        pub(super) unsafe fn $name(a: [$u; 2], b: [$u; 2], op: Operation) -> [$u; 2] {
            // SAFETY: every load reads two initialized integer lanes;
            // reinterpretation performs no rounded FP arithmetic.
            unsafe {
                let load = |bits: [$u; 2]| $to($load(bits.as_ptr()));
                let x = load([a[0] ^ $sign, a[1]]);
                let y = load(match op {
                    Operation::Sub => [b[1], b[0] ^ $sign],
                    _ => [b[0] ^ $sign, b[1]],
                });

                let lo: $u;
                let hi: $u;

                match op {
                    Operation::Add | Operation::Sub => asm!(
                        $add,
                        $lo,
                        $hi,
                        x = inout(vreg) x => _,
                        y = in(vreg) y,
                        lo = out(reg) lo,
                        hi = out(reg) hi,
                        options(nomem, nostack, preserves_flags)
                    ),
                    Operation::Mul | Operation::Div => {
                        let x0 = load([a[0] ^ $sign, a[0]]);
                        let x1 = load([a[1] ^ $sign, a[1]]);
                        let y0 = load([b[0], b[0]]);
                        let y1 = load([b[1], b[1]]);

                        macro_rules! corners {
                            ($op:literal) => {
                                asm!(
                                    concat!($op, " {q:v}, {x:v}, {y1:v}"),
                                    concat!($op, " {r:v}, {x1:v}, {y0:v}"),
                                    concat!($op, " {s:v}, {x1:v}, {y1:v}"),
                                    concat!($op, " {x:v}, {x:v}, {y0:v}"),
                                    concat!($max, " {x:v}, {x:v}, {q:v}"),
                                    concat!($max, " {r:v}, {r:v}, {s:v}"),
                                    concat!($max, " {x:v}, {x:v}, {r:v}"),
                                    $lo,
                                    $hi,
                                    x = inout(vreg) x0 => _,
                                    x1 = in(vreg) x1,
                                    y0 = in(vreg) y0,
                                    y1 = in(vreg) y1,
                                    q = out(vreg) _,
                                    r = out(vreg) _,
                                    s = out(vreg) _,
                                    lo = out(reg) lo,
                                    hi = out(reg) hi,
                                    options(nomem, nostack, preserves_flags)
                                )
                            };
                        }

                        match op {
                            Operation::Mul => corners!($mul),
                            _ => corners!($div),
                        }
                    }
                }

                [lo, hi]
            }
        }
    };
}

arithmetic!(
    single,
    u32,
    vld1_u32,
    vreinterpret_f32_u32,
    1 << 31,
    "fadd.2s {x:v}, {x:v}, {y:v}",
    "fmul.2s",
    "fdiv.2s",
    "fmax.2s",
    "umov {lo:w}, {x:v}.s[0]",
    "umov {hi:w}, {x:v}.s[1]"
);

arithmetic!(
    double,
    u64,
    vld1q_u64,
    vreinterpretq_f64_u64,
    1 << 63,
    "fadd.2d {x:v}, {x:v}, {y:v}",
    "fmul.2d",
    "fdiv.2d",
    "fmax.2d",
    "umov {lo}, {x:v}.d[0]",
    "umov {hi}, {x:v}.d[1]"
);

//! Hardware floating-point environment control for interval kernels and adapters.
//!
//! [`Batch`] is a private arithmetic scope holding directed upward rounding for
//! library-controlled kernels; no user callbacks run with directed rounding.
//! [`with_nearest`] temporarily restores Rust's default round-to-nearest-even
//! environment with gradual underflow for string-based converters invoked from
//! an enclosing non-default FP environment.

#[cfg(feature = "alloc")]
use super::Interval;
use super::{EnclosureScalar, kernel as k};
use k::Endpoint;

/// Run `f(lower, upper)` under Rust's default floating-point control state
/// (round-to-nearest-even with gradual underflow and masked exceptions),
/// restoring the caller's control register on normal return and panic unwind.
///
/// The string slices are threaded through the entry barrier and the return
/// value through the exit barrier so the compiler cannot hoist dependent
/// parsing before the environment switch or sink it after restoration.
pub fn with_nearest<T>(lower: &str, upper: &str, f: impl FnOnce(&str, &str) -> T) -> T {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        struct Restore {
            saved: u64,
            active: bool,
        }

        impl Drop for Restore {
            fn drop(&mut self) {
                if self.active {
                    arch::set_control(self.saved);
                }
            }
        }

        let saved: u64;
        let mut lp = lower.as_ptr();
        let mut ll = lower.len();
        let mut up = upper.as_ptr();
        let mut ul = upper.len();

        // SAFETY: the assembly preserves all four pointer/length inputs while
        // masking traps and setting RNE with gradual underflow. Opaque outputs
        // establish compiler dependencies for dependent string parsing.
        unsafe {
            core::arch::asm!(
                "mrs {saved}, fpcr",
                "msr fpcr, xzr",
                "/* {lp} {ll} {up} {ul} */",
                saved = out(reg) saved,
                lp = inout(reg) lp,
                ll = inout(reg) ll,
                up = inout(reg) up,
                ul = inout(reg) ul,
                options(nostack, preserves_flags)
            );
        }

        let mut restore = Restore {
            saved,
            active: true,
        };

        // SAFETY: entry assembly left both valid UTF-8 slices unchanged.
        let (lower, upper) = unsafe {
            (
                core::str::from_utf8_unchecked(core::slice::from_raw_parts(lp, ll)),
                core::str::from_utf8_unchecked(core::slice::from_raw_parts(up, ul)),
            )
        };

        let result = f(lower, upper);

        // SAFETY: `result` is initialized before this opaque memory access.
        // The scope restores exactly the control word captured at entry.
        unsafe {
            core::arch::asm!(
                "msr fpcr, {saved}",
                "/* {result} */",
                saved = in(reg) saved,
                result = in(reg) &result,
                options(nostack, preserves_flags)
            );
        }

        restore.active = false;
        result
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        // Default x86_64 MXCSR: all SIMD FP exceptions masked (bits 7..=12 = 0x1F80),
        // round-to-nearest-even (bits 13..=14 = 0), gradual underflow (FTZ=0, DAZ=0).
        const DEFAULT_MXCSR: u32 = 0x1F80;

        struct Restore {
            saved: u32,
            active: bool,
        }

        impl Drop for Restore {
            fn drop(&mut self) {
                if self.active {
                    let saved = self.saved;

                    // SAFETY: restores the thread's original MXCSR saved on entry.
                    unsafe {
                        core::arch::asm!(
                            "ldmxcsr [{ptr}]",
                            ptr = in(reg) &saved,
                            options(nostack, preserves_flags)
                        );
                    }
                }
            }
        }

        let mut saved: u32 = 0;
        let default_word: u32 = DEFAULT_MXCSR;
        let mut lp = lower.as_ptr();
        let mut ll = lower.len();
        let mut up = upper.as_ptr();
        let mut ul = upper.len();

        // SAFETY: saves current MXCSR into `saved` and loads default RNE + gradual
        // underflow state while preserving all four slice pointer/length registers
        // as opaque compiler barriers so parsing cannot be hoisted before ldmxcsr.
        unsafe {
            core::arch::asm!(
                "stmxcsr [{saved}]",
                "ldmxcsr [{default_word}]",
                "/* {lp} {ll} {up} {ul} */",
                saved = in(reg) &mut saved,
                default_word = in(reg) &default_word,
                lp = inout(reg) lp,
                ll = inout(reg) ll,
                up = inout(reg) up,
                ul = inout(reg) ul,
                options(nostack, preserves_flags)
            );
        }

        let mut restore = Restore {
            saved,
            active: true,
        };

        // SAFETY: entry assembly left both valid UTF-8 slices unchanged.
        let (lower, upper) = unsafe {
            (
                core::str::from_utf8_unchecked(core::slice::from_raw_parts(lp, ll)),
                core::str::from_utf8_unchecked(core::slice::from_raw_parts(up, ul)),
            )
        };

        let result = f(lower, upper);

        // SAFETY: `result` is initialized before this opaque memory dependency,
        // preventing parsing from sinking past the MXCSR restoration.
        unsafe {
            core::arch::asm!(
                "ldmxcsr [{saved}]",
                "/* {result} */",
                saved = in(reg) &saved,
                result = in(reg) &result,
                options(nostack, preserves_flags)
            );
        }

        restore.active = false;
        result
    }

    #[cfg(not(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri))))]
    f(lower, upper)
}

#[derive(Clone, Copy)]
pub(crate) enum Operation {
    Add,
    Sub,
    Mul,
    Div,
}

/// Possession of this private token guarantees upward rounding with gradual
/// underflow. Its lifetime contains a complete library-controlled kernel.
pub(crate) struct Batch {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    saved: u64,
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    saved: u32,
    // The rounding state belongs to this thread; neither the token nor a
    // reference to it may cross a thread boundary. This marker allocates nothing.
    thread: core::marker::PhantomData<*mut ()>,
}

impl Batch {
    #[inline]
    pub(crate) fn new() -> Self {
        #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
        {
            let saved = arch::control();
            arch::set_control(arch::UPWARD);

            Self {
                saved,
                thread: core::marker::PhantomData,
            }
        }

        #[cfg(not(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri))))]
        Self {
            thread: core::marker::PhantomData,
        }
    }

    /// Execute a library-controlled kernel inside a scoped directed-rounding `Batch`.
    #[cfg(feature = "alloc")]
    #[inline]
    pub(crate) fn run<R>(f: impl FnOnce(&Self) -> R) -> R {
        let batch = Self::new();
        f(&batch)
    }

    #[inline]
    pub(crate) fn calculate<F: EnclosureScalar>(
        &self,
        a: (Endpoint<F>, Endpoint<F>),
        b: (Endpoint<F>, Endpoint<F>),
        op: Operation,
    ) -> (Endpoint<F>, Endpoint<F>) {
        #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
        if [a.0, a.1, b.0, b.1].into_iter().all(k::is_finite) {
            let bits = self.direct::<F>(
                [a.0.to_bits(), a.1.to_bits()],
                [b.0.to_bits(), b.1.to_bits()],
                op,
            );

            return (
                Endpoint::from_bits(bits[0] ^ F::SIGN_BITS),
                Endpoint::from_bits(bits[1]),
            );
        }

        // Rays, overflowed intermediates, and unsupported architectures use the
        // same integer semantics as scalar operators. This performs no FP math.
        match op {
            Operation::Add => (k::add(a.0, b.0, false), k::add(a.1, b.1, true)),
            Operation::Sub => (
                k::add(a.0, k::negate(b.1), false),
                k::add(a.1, k::negate(b.0), true),
            ),
            Operation::Mul => super::corners(a, b, k::multiply),
            Operation::Div => super::corners(a, b, k::divide),
        }
    }

    #[cfg(feature = "alloc")]
    #[inline]
    pub(crate) fn add<F: EnclosureScalar>(&self, a: Interval<F>, b: Interval<F>) -> Interval<F> {
        Interval::raw(
            a.bounds
                .zip(b.bounds)
                .map(|(a, b)| self.calculate(a, b, Operation::Add)),
        )
    }

    #[cfg(feature = "alloc")]
    #[inline]
    pub(crate) fn sub<F: EnclosureScalar>(&self, a: Interval<F>, b: Interval<F>) -> Interval<F> {
        Interval::raw(
            a.bounds
                .zip(b.bounds)
                .map(|(a, b)| self.calculate(a, b, Operation::Sub)),
        )
    }

    #[cfg(feature = "alloc")]
    #[inline]
    pub(crate) fn mul<F: EnclosureScalar>(&self, a: Interval<F>, b: Interval<F>) -> Interval<F> {
        Interval::raw(
            a.bounds
                .zip(b.bounds)
                .map(|(a, b)| self.calculate(a, b, Operation::Mul)),
        )
    }

    #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
    #[inline(always)]
    fn direct<F: EnclosureScalar>(&self, a: [u64; 2], b: [u64; 2], op: Operation) -> [u64; 2] {
        // SAFETY: a private Batch token holds the mode throughout this call.
        // Encodings are binary32 or binary64, sealed by EnclosureScalar.
        unsafe {
            if F::FRACTION == 23 {
                arch::single(a.map(|v| v as u32), b.map(|v| v as u32), op).map(u64::from)
            } else {
                arch::double(a, b, op)
            }
        }
    }
}

impl Drop for Batch {
    #[inline]
    fn drop(&mut self) {
        #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
        arch::set_control(self.saved);
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod arch {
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
            pub(super) unsafe fn $name(
                a: [$u; 2],
                b: [$u; 2],
                op: Operation,
            ) -> [$u; 2] {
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
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod arch {
    use core::arch::asm;

    use super::Operation;

    // Mask all SIMD FP exceptions (0x1F80), set round-toward-+inf (RC = 10 -> 2 << 13),
    // and keep gradual underflow enabled (FTZ = 0, DAZ = 0).
    pub(super) const UPWARD: u32 = 0x1F80 | (2 << 13);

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

    // Every math block returns opaque INTEGER registers so LLVM never sees a
    // floating result-to-bits cast that it could fold or hoist under default RNE
    // assumptions (especially under FTZ/DAZ and link-time optimization).
    #[inline(always)]
    pub(super) unsafe fn single(a: [u32; 2], b: [u32; 2], op: Operation) -> [u32; 2] {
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
    pub(super) unsafe fn double(a: [u64; 2], b: [u64; 2], op: Operation) -> [u64; 2] {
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
}

#[cfg(test)]
mod tests {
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
}

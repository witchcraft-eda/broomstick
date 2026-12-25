//! Hardware floating-point environment control for interval kernels and adapters.
//!
//! [`Batch`] is a private arithmetic scope holding directed upward rounding for
//! library-controlled kernels; no user callbacks run with directed rounding.
//! [`with_nearest`] temporarily restores Rust's default round-to-nearest-even
//! environment with gradual underflow for string-based converters invoked from
//! an enclosing non-default FP environment.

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
    #[cfg(target_arch = "aarch64")]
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

    #[cfg(target_arch = "x86_64")]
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

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    f(lower, upper)
}

#[derive(Clone, Copy)]
pub(super) enum Operation {
    Add,
    Sub,
    Mul,
    Div,
}

/// Possession of this private token guarantees upward rounding with gradual
/// underflow. Its lifetime contains a complete library-controlled kernel.
pub(super) struct Batch {
    #[cfg(target_arch = "aarch64")]
    saved: u64,
    // The rounding state belongs to this thread; neither the token nor a
    // reference to it may cross a thread boundary. This marker allocates nothing.
    thread: core::marker::PhantomData<*mut ()>,
}

impl Batch {
    #[inline]
    pub(super) fn new() -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            let saved = arch::control();
            arch::set_control(arch::UPWARD);

            Self {
                saved,
                thread: core::marker::PhantomData,
            }
        }

        #[cfg(not(target_arch = "aarch64"))]
        Self {
            thread: core::marker::PhantomData,
        }
    }

    #[inline]
    pub(super) fn calculate<F: EnclosureScalar>(
        &self,
        a: (Endpoint<F>, Endpoint<F>),
        b: (Endpoint<F>, Endpoint<F>),
        op: Operation,
    ) -> (Endpoint<F>, Endpoint<F>) {
        #[cfg(target_arch = "aarch64")]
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

    #[cfg(target_arch = "aarch64")]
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
        #[cfg(target_arch = "aarch64")]
        arch::set_control(self.saved);
    }
}

#[cfg(target_arch = "aarch64")]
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

#[cfg(test)]
mod tests {
    #[test]
    fn with_nearest_forwards_inputs_and_result() {
        let parsed: (f64, f64) = super::with_nearest("1.25", "2.5", |a, b| {
            (a.parse().unwrap(), b.parse().unwrap())
        });
        assert_eq!(parsed, (1.25, 2.5));
    }

    #[cfg(target_arch = "aarch64")]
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

    #[cfg(target_arch = "aarch64")]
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

    #[cfg(target_arch = "x86_64")]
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

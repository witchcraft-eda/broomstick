//! AArch64 NEON directed-rounding interval kernels and FPCR control.
//!
//! Provides:
//! - Scalar/pair `single` & `double` arithmetic plus register-resident
//!   `mul_add_single` & `mul_add_double`.
//! - 4-strip vectorized NEON `elementwise_f64_neon` & `elementwise_f32_neon`
//!   (processing 8 `f64` or 16 `f32` intervals per loop without GPR round-trips).
//! - Register-resident vectorized NEON `dot_f64_neon` & `dot_f32_neon`
//!   preserving exact left-to-right input-order accumulation.
//! - Register-blocked `1×4` NEON `gemm_f64_neon` & `gemm_f32_neon` micro-kernels
//!   preserving exact `k = 0..K` accumulation order with zero heap allocations.

use core::arch::{aarch64::*, asm};

use broomstick_views::{MatrixView, MatrixViewMut};

use super::{Batch, EnclosureScalar, Endpoint, Interval, OP_ADD, OP_MUL, OP_SUB, Operation};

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

/// Register-resident `sum + (a * b)` in binary32 under active FPCR upward rounding.
#[inline(always)]
pub(super) unsafe fn mul_add_single(sum: [u32; 2], a: [u32; 2], b: [u32; 2]) -> [u32; 2] {
    const SIGN: u32 = 1 << 31;

    // SAFETY: caller holds a private `Batch` token guaranteeing FPCR upward
    // rounding with gradual underflow; all 6 binary32 operands are finite.
    unsafe {
        let load = |bits: [u32; 2]| vreinterpret_f32_u32(vld1_u32(bits.as_ptr()));
        let acc = load([sum[0] ^ SIGN, sum[1]]);
        let x0 = load([a[0] ^ SIGN, a[0]]);
        let x1 = load([a[1] ^ SIGN, a[1]]);
        let y0 = load([b[0], b[0]]);
        let y1 = load([b[1], b[1]]);
        let lo: u32;
        let hi: u32;

        asm!(
            "fmul.2s {q:v}, {x0:v}, {y1:v}",
            "fmul.2s {r:v}, {x1:v}, {y0:v}",
            "fmul.2s {s:v}, {x1:v}, {y1:v}",
            "fmul.2s {x0:v}, {x0:v}, {y0:v}",
            "fmax.2s {x0:v}, {x0:v}, {q:v}",
            "fmax.2s {r:v}, {r:v}, {s:v}",
            "fmax.2s {x0:v}, {x0:v}, {r:v}",
            "fadd.2s {acc:v}, {acc:v}, {x0:v}",
            "umov {lo:w}, {acc:v}.s[0]",
            "umov {hi:w}, {acc:v}.s[1]",
            acc = inout(vreg) acc => _,
            x0 = inout(vreg) x0 => _,
            x1 = in(vreg) x1,
            y0 = in(vreg) y0,
            y1 = in(vreg) y1,
            q = out(vreg) _,
            r = out(vreg) _,
            s = out(vreg) _,
            lo = lateout(reg) lo,
            hi = lateout(reg) hi,
            options(nomem, nostack, preserves_flags)
        );

        [lo, hi]
    }
}

/// Register-resident `sum + (a * b)` in binary64 under active FPCR upward rounding.
#[inline(always)]
pub(super) unsafe fn mul_add_double(sum: [u64; 2], a: [u64; 2], b: [u64; 2]) -> [u64; 2] {
    const SIGN: u64 = 1 << 63;

    // SAFETY: caller holds a private `Batch` token guaranteeing FPCR upward
    // rounding with gradual underflow; all 6 binary64 operands are finite.
    unsafe {
        let load = |bits: [u64; 2]| vreinterpretq_f64_u64(vld1q_u64(bits.as_ptr()));
        let acc = load([sum[0] ^ SIGN, sum[1]]);
        let x0 = load([a[0] ^ SIGN, a[0]]);
        let x1 = load([a[1] ^ SIGN, a[1]]);
        let y0 = load([b[0], b[0]]);
        let y1 = load([b[1], b[1]]);
        let lo: u64;
        let hi: u64;

        asm!(
            "fmul.2d {q:v}, {x0:v}, {y1:v}",
            "fmul.2d {r:v}, {x1:v}, {y0:v}",
            "fmul.2d {s:v}, {x1:v}, {y1:v}",
            "fmul.2d {x0:v}, {x0:v}, {y0:v}",
            "fmax.2d {x0:v}, {x0:v}, {q:v}",
            "fmax.2d {r:v}, {r:v}, {s:v}",
            "fmax.2d {x0:v}, {x0:v}, {r:v}",
            "fadd.2d {acc:v}, {acc:v}, {x0:v}",
            "umov {lo}, {acc:v}.d[0]",
            "umov {hi}, {acc:v}.d[1]",
            acc = inout(vreg) acc => _,
            x0 = inout(vreg) x0 => _,
            x1 = in(vreg) x1,
            y0 = in(vreg) y0,
            y1 = in(vreg) y1,
            q = out(vreg) _,
            r = out(vreg) _,
            s = out(vreg) _,
            lo = lateout(reg) lo,
            hi = lateout(reg) hi,
            options(nomem, nostack, preserves_flags)
        );

        [lo, hi]
    }
}

#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct ChunkF64Neon {
    a_lo: [u64; 2],
    a_hi: [u64; 2],
    b_lo: [u64; 2],
    b_hi: [u64; 2],
    out_lo: [u64; 2],
    out_hi: [u64; 2],
}

impl ChunkF64Neon {
    const fn zeroed() -> Self {
        Self {
            a_lo: [0; 2],
            a_hi: [0; 2],
            b_lo: [0; 2],
            b_hi: [0; 2],
            out_lo: [0; 2],
            out_hi: [0; 2],
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct ChunkF32Neon {
    a_lo: [u32; 4],
    a_hi: [u32; 4],
    b_lo: [u32; 4],
    b_hi: [u32; 4],
    out_lo: [u32; 4],
    out_hi: [u32; 4],
}

impl ChunkF32Neon {
    const fn zeroed() -> Self {
        Self {
            a_lo: [0; 4],
            a_hi: [0; 4],
            b_lo: [0; 4],
            b_hi: [0; 4],
            out_lo: [0; 4],
            out_hi: [0; 4],
        }
    }
}

macro_rules! exec_neon_strips {
    ($op_const:expr, $buf_ptr:expr, $count:expr, $fneg:literal, $fadd:literal, $fmul:literal, $fdiv:literal, $fmax:literal) => {
        match $op_const {
            OP_ADD => asm!(
                "2:",
                "ldp {al:q}, {ah:q}, [{buf}]",
                "ldp {bl:q}, {bh:q}, [{buf}, #32]",
                concat!($fadd, " {oh:v}, {ah:v}, {bh:v}"),
                concat!($fneg, " {al:v}, {al:v}"),
                concat!($fneg, " {bl:v}, {bl:v}"),
                concat!($fadd, " {ol:v}, {al:v}, {bl:v}"),
                concat!($fneg, " {ol:v}, {ol:v}"),
                "stp {ol:q}, {oh:q}, [{buf}, #64]",
                "add {buf}, {buf}, #96",
                "subs {rem}, {rem}, #1",
                "b.ne 2b",
                buf = inout(reg) $buf_ptr => _,
                rem = inout(reg) $count => _,
                al = out(vreg) _,
                ah = out(vreg) _,
                bl = out(vreg) _,
                bh = out(vreg) _,
                ol = out(vreg) _,
                oh = out(vreg) _,
                options(nostack)
            ),
            OP_SUB => asm!(
                "2:",
                "ldp {al:q}, {ah:q}, [{buf}]",
                "ldp {bl:q}, {bh:q}, [{buf}, #32]",
                concat!($fneg, " {bl:v}, {bl:v}"),
                concat!($fadd, " {oh:v}, {ah:v}, {bl:v}"),
                concat!($fneg, " {al:v}, {al:v}"),
                concat!($fadd, " {ol:v}, {al:v}, {bh:v}"),
                concat!($fneg, " {ol:v}, {ol:v}"),
                "stp {ol:q}, {oh:q}, [{buf}, #64]",
                "add {buf}, {buf}, #96",
                "subs {rem}, {rem}, #1",
                "b.ne 2b",
                buf = inout(reg) $buf_ptr => _,
                rem = inout(reg) $count => _,
                al = out(vreg) _,
                ah = out(vreg) _,
                bl = out(vreg) _,
                bh = out(vreg) _,
                ol = out(vreg) _,
                oh = out(vreg) _,
                options(nostack)
            ),
            OP_MUL => asm!(
                "2:",
                "ldp {al:q}, {ah:q}, [{buf}]",
                "ldp {bl:q}, {bh:q}, [{buf}, #32]",
                concat!($fmul, " {p0:v}, {al:v}, {bl:v}"),
                concat!($fmul, " {p1:v}, {al:v}, {bh:v}"),
                concat!($fmul, " {p2:v}, {ah:v}, {bl:v}"),
                concat!($fmul, " {p3:v}, {ah:v}, {bh:v}"),
                concat!($fmax, " {p0:v}, {p0:v}, {p1:v}"),
                concat!($fmax, " {p2:v}, {p2:v}, {p3:v}"),
                concat!($fmax, " {oh:v}, {p0:v}, {p2:v}"),
                concat!($fneg, " {al:v}, {al:v}"),
                concat!($fneg, " {ah:v}, {ah:v}"),
                concat!($fmul, " {p0:v}, {al:v}, {bl:v}"),
                concat!($fmul, " {p1:v}, {al:v}, {bh:v}"),
                concat!($fmul, " {p2:v}, {ah:v}, {bl:v}"),
                concat!($fmul, " {p3:v}, {ah:v}, {bh:v}"),
                concat!($fmax, " {p0:v}, {p0:v}, {p1:v}"),
                concat!($fmax, " {p2:v}, {p2:v}, {p3:v}"),
                concat!($fmax, " {ol:v}, {p0:v}, {p2:v}"),
                concat!($fneg, " {ol:v}, {ol:v}"),
                "stp {ol:q}, {oh:q}, [{buf}, #64]",
                "add {buf}, {buf}, #96",
                "subs {rem}, {rem}, #1",
                "b.ne 2b",
                buf = inout(reg) $buf_ptr => _,
                rem = inout(reg) $count => _,
                al = out(vreg) _,
                ah = out(vreg) _,
                bl = out(vreg) _,
                bh = out(vreg) _,
                p0 = out(vreg) _,
                p1 = out(vreg) _,
                p2 = out(vreg) _,
                p3 = out(vreg) _,
                ol = out(vreg) _,
                oh = out(vreg) _,
                options(nostack)
            ),
            _ => asm!(
                "2:",
                "ldp {al:q}, {ah:q}, [{buf}]",
                "ldp {bl:q}, {bh:q}, [{buf}, #32]",
                concat!($fdiv, " {p0:v}, {al:v}, {bl:v}"),
                concat!($fdiv, " {p1:v}, {al:v}, {bh:v}"),
                concat!($fdiv, " {p2:v}, {ah:v}, {bl:v}"),
                concat!($fdiv, " {p3:v}, {ah:v}, {bh:v}"),
                concat!($fmax, " {p0:v}, {p0:v}, {p1:v}"),
                concat!($fmax, " {p2:v}, {p2:v}, {p3:v}"),
                concat!($fmax, " {oh:v}, {p0:v}, {p2:v}"),
                concat!($fneg, " {al:v}, {al:v}"),
                concat!($fneg, " {ah:v}, {ah:v}"),
                concat!($fdiv, " {p0:v}, {al:v}, {bl:v}"),
                concat!($fdiv, " {p1:v}, {al:v}, {bh:v}"),
                concat!($fdiv, " {p2:v}, {ah:v}, {bl:v}"),
                concat!($fdiv, " {p3:v}, {ah:v}, {bh:v}"),
                concat!($fmax, " {p0:v}, {p0:v}, {p1:v}"),
                concat!($fmax, " {p2:v}, {p2:v}, {p3:v}"),
                concat!($fmax, " {ol:v}, {p0:v}, {p2:v}"),
                concat!($fneg, " {ol:v}, {ol:v}"),
                "stp {ol:q}, {oh:q}, [{buf}, #64]",
                "add {buf}, {buf}, #96",
                "subs {rem}, {rem}, #1",
                "b.ne 2b",
                buf = inout(reg) $buf_ptr => _,
                rem = inout(reg) $count => _,
                al = out(vreg) _,
                ah = out(vreg) _,
                bl = out(vreg) _,
                bh = out(vreg) _,
                p0 = out(vreg) _,
                p1 = out(vreg) _,
                p2 = out(vreg) _,
                p3 = out(vreg) _,
                ol = out(vreg) _,
                oh = out(vreg) _,
                options(nostack)
            ),
        }
    };
}

macro_rules! impl_neon_elementwise {
    (
        $fn_name:ident,
        $chunk_ty:ty,
        $lanes:expr,
        $u:ty,
        $sign:expr,
        $inf:expr,
        $fneg:literal,
        $fadd:literal,
        $fmul:literal,
        $fdiv:literal,
        $fmax:literal
    ) => {
        pub(super) unsafe fn $fn_name<const OP: u8, F: EnclosureScalar>(
            batch: &Batch,
            left: &[Interval<F>],
            right: &[Interval<F>],
            output: &mut [Interval<F>],
        ) {
            const MAG_MASK: $u = !$sign;
            const INF: $u = $inf;
            const W: usize = $lanes;
            const STRIPS: usize = 4;
            const BLOCK: usize = W * STRIPS;

            let op = Operation::from_code(OP);
            let len = output.len();
            let mut i = 0_usize;
            let mut chunks = [<$chunk_ty>::zeroed(); STRIPS];

            while i + BLOCK <= len {
                let ls = &left[i..i + BLOCK];
                let rs = &right[i..i + BLOCK];
                let os = &mut output[i..i + BLOCK];
                let mut all_ok = true;

                // Phase 1: gather 4 independent strips (384 bytes, 3 Apple Silicon cache lines)
                // into 16-byte-aligned SoA chunks.
                for (s, c) in chunks.iter_mut().enumerate() {
                    let base = s * W;

                    for j in 0..W {
                        let (Some((al, ah)), Some((bl, bh))) =
                            (ls[base + j].bounds, rs[base + j].bounds)
                        else {
                            all_ok = false;
                            break;
                        };
                        let al_b = al.to_bits() as $u;
                        let ah_b = ah.to_bits() as $u;
                        let bl_b = bl.to_bits() as $u;
                        let bh_b = bh.to_bits() as $u;
                        let bad = ((al_b & MAG_MASK) >= INF)
                            | ((ah_b & MAG_MASK) >= INF)
                            | ((bl_b & MAG_MASK) >= INF)
                            | ((bh_b & MAG_MASK) >= INF);

                        if bad {
                            all_ok = false;
                            break;
                        }

                        c.a_lo[j] = al_b;
                        c.a_hi[j] = ah_b;
                        c.b_lo[j] = bl_b;
                        c.b_hi[j] = bh_b;
                    }

                    if !all_ok {
                        break;
                    }
                }

                if all_ok {
                    let buf = (&raw mut chunks).cast::<u8>();

                    // Phase 2: execute all 4 strips in one pipelined NEON loop.
                    // SAFETY: `batch` holds FPCR upward rounding with gradual underflow;
                    // all `4 * W` lanes are finite binary encodings (and divisors exclude
                    // zero for Div); `chunks` is 4 contiguous 96-byte 16-byte-aligned strips.
                    unsafe {
                        exec_neon_strips!(OP, buf, STRIPS, $fneg, $fadd, $fmul, $fdiv, $fmax);
                    }

                    // Phase 3: scatter completed strips back to `output`.
                    for (s, c) in chunks.iter().enumerate() {
                        let base = s * W;

                        for j in 0..W {
                            os[base + j] = Interval::raw(Some((
                                Endpoint::from_bits(u64::from(c.out_lo[j])),
                                Endpoint::from_bits(u64::from(c.out_hi[j])),
                            )));
                        }
                    }
                } else {
                    for j in 0..BLOCK {
                        os[j] = Interval::raw(
                            ls[j]
                                .bounds
                                .zip(rs[j].bounds)
                                .map(|(a, b)| batch.calculate(a, b, op)),
                        );
                    }
                }

                i += BLOCK;
            }

            // Single-strip remainder (`W` elements at a time).
            while i + W <= len {
                let ls = &left[i..i + W];
                let rs = &right[i..i + W];
                let os = &mut output[i..i + W];
                let c = &mut chunks[0];
                let mut all_ok = true;

                for j in 0..W {
                    let (Some((al, ah)), Some((bl, bh))) = (ls[j].bounds, rs[j].bounds) else {
                        all_ok = false;
                        break;
                    };
                    let al_b = al.to_bits() as $u;
                    let ah_b = ah.to_bits() as $u;
                    let bl_b = bl.to_bits() as $u;
                    let bh_b = bh.to_bits() as $u;
                    let bad = ((al_b & MAG_MASK) >= INF)
                        | ((ah_b & MAG_MASK) >= INF)
                        | ((bl_b & MAG_MASK) >= INF)
                        | ((bh_b & MAG_MASK) >= INF);

                    if bad {
                        all_ok = false;
                        break;
                    }

                    c.a_lo[j] = al_b;
                    c.a_hi[j] = ah_b;
                    c.b_lo[j] = bl_b;
                    c.b_hi[j] = bh_b;
                }

                if all_ok {
                    let buf = (&raw mut chunks[0]).cast::<u8>();

                    // SAFETY: same preconditions as the 4-strip loop above for 1 strip.
                    unsafe {
                        exec_neon_strips!(OP, buf, 1_usize, $fneg, $fadd, $fmul, $fdiv, $fmax);
                    }

                    let c = &chunks[0];

                    for j in 0..W {
                        os[j] = Interval::raw(Some((
                            Endpoint::from_bits(u64::from(c.out_lo[j])),
                            Endpoint::from_bits(u64::from(c.out_hi[j])),
                        )));
                    }
                } else {
                    for j in 0..W {
                        os[j] = Interval::raw(
                            ls[j]
                                .bounds
                                .zip(rs[j].bounds)
                                .map(|(a, b)| batch.calculate(a, b, op)),
                        );
                    }
                }

                i += W;
            }

            while i < len {
                output[i] = Interval::raw(
                    left[i]
                        .bounds
                        .zip(right[i].bounds)
                        .map(|(a, b)| batch.calculate(a, b, op)),
                );
                i += 1;
            }
        }
    };
}

impl_neon_elementwise!(
    elementwise_f64_neon,
    ChunkF64Neon,
    2,
    u64,
    1_u64 << 63,
    0x7ff0_0000_0000_0000_u64,
    "fneg.2d",
    "fadd.2d",
    "fmul.2d",
    "fdiv.2d",
    "fmax.2d"
);

impl_neon_elementwise!(
    elementwise_f32_neon,
    ChunkF32Neon,
    4,
    u32,
    1_u32 << 31,
    0x7f80_0000_u32,
    "fneg.4s",
    "fadd.4s",
    "fmul.4s",
    "fdiv.4s",
    "fmax.4s"
);

/// Register-resident NEON `f64` dot product preserving exact left-to-right
/// accumulation order with zero heap allocations.
pub(super) unsafe fn dot_f64_neon<F: EnclosureScalar>(
    batch: &Batch,
    left: &[Interval<F>],
    right: &[Interval<F>],
) -> Interval<F> {
    const SIGN: u64 = 1_u64 << 63;
    const MAG_MASK: u64 = !SIGN;
    const INF: u64 = 0x7ff0_0000_0000_0000_u64;
    const BLOCK: usize = 64;

    #[repr(C, align(16))]
    struct DotBufF64 {
        a_lo: [u64; BLOCK],
        a_hi: [u64; BLOCK],
        b_lo: [u64; BLOCK],
        b_hi: [u64; BLOCK],
    }

    let len = left.len();
    let mut buf = DotBufF64 {
        a_lo: [0; BLOCK],
        a_hi: [0; BLOCK],
        b_lo: [0; BLOCK],
        b_hi: [0; BLOCK],
    };
    let mut acc = Interval::<F>::ZERO;
    let mut i = 0_usize;

    while i + 2 <= len {
        let count = ((len - i) & !1).min(BLOCK);
        let ls = &left[i..i + count];
        let rs = &right[i..i + count];
        let mut all_ok = !acc.is_empty();

        if all_ok {
            for j in 0..count {
                if let (Some((al, ah)), Some((bl, bh))) = (ls[j].bounds, rs[j].bounds) {
                    let al_b = al.to_bits();
                    let ah_b = ah.to_bits();
                    let bl_b = bl.to_bits();
                    let bh_b = bh.to_bits();

                    if (al_b & MAG_MASK) >= INF
                        || (ah_b & MAG_MASK) >= INF
                        || (bl_b & MAG_MASK) >= INF
                        || (bh_b & MAG_MASK) >= INF
                    {
                        all_ok = false;
                        break;
                    }

                    buf.a_lo[j] = al_b;
                    buf.a_hi[j] = ah_b;
                    buf.b_lo[j] = bl_b;
                    buf.b_hi[j] = bh_b;
                } else {
                    all_ok = false;
                    break;
                }
            }
        }

        if all_ok {
            if let Some((s_lo, s_hi)) = acc.bounds {
                let mut acc_pair = [s_lo.to_bits() ^ SIGN, s_hi.to_bits()];
                let pairs = count / 2;
                let p_al = buf.a_lo.as_ptr();
                let p_ah = buf.a_hi.as_ptr();
                let p_bl = buf.b_lo.as_ptr();
                let p_bh = buf.b_hi.as_ptr();
                let rem = pairs;

                // SAFETY: `batch` holds FPCR upward rounding with gradual underflow;
                // all `count = 2 * pairs` input intervals are finite; `acc_pair` holds
                // `[-lo, hi]` (never `-inf` for any nonempty interval); all buffers are
                // 16-byte aligned and contain at least `count` initialized `u64` lanes.
                unsafe {
                    asm!(
                        "ldr {acc:q}, [{acc_ptr}]",
                        "2:",
                        "ldr {al:q}, [{p_al}], #16",
                        "ldr {ah:q}, [{p_ah}], #16",
                        "ldr {bl:q}, [{p_bl}], #16",
                        "ldr {bh:q}, [{p_bh}], #16",
                        "fmul.2d {p0:v}, {al:v}, {bl:v}",
                        "fmul.2d {p1:v}, {al:v}, {bh:v}",
                        "fmul.2d {p2:v}, {ah:v}, {bl:v}",
                        "fmul.2d {p3:v}, {ah:v}, {bh:v}",
                        "fmax.2d {p0:v}, {p0:v}, {p1:v}",
                        "fmax.2d {p2:v}, {p2:v}, {p3:v}",
                        "fmax.2d {hi:v}, {p0:v}, {p2:v}",
                        "fneg.2d {al:v}, {al:v}",
                        "fneg.2d {ah:v}, {ah:v}",
                        "fmul.2d {p0:v}, {al:v}, {bl:v}",
                        "fmul.2d {p1:v}, {al:v}, {bh:v}",
                        "fmul.2d {p2:v}, {ah:v}, {bl:v}",
                        "fmul.2d {p3:v}, {ah:v}, {bh:v}",
                        "fmax.2d {p0:v}, {p0:v}, {p1:v}",
                        "fmax.2d {p2:v}, {p2:v}, {p3:v}",
                        "fmax.2d {nlo:v}, {p0:v}, {p2:v}",
                        "trn1.2d {t0:v}, {nlo:v}, {hi:v}",
                        "trn2.2d {t1:v}, {nlo:v}, {hi:v}",
                        "fadd.2d {acc:v}, {acc:v}, {t0:v}",
                        "fadd.2d {acc:v}, {acc:v}, {t1:v}",
                        "subs {rem}, {rem}, #1",
                        "b.ne 2b",
                        "str {acc:q}, [{acc_ptr}]",
                        acc_ptr = in(reg) acc_pair.as_mut_ptr(),
                        p_al = inout(reg) p_al => _,
                        p_ah = inout(reg) p_ah => _,
                        p_bl = inout(reg) p_bl => _,
                        p_bh = inout(reg) p_bh => _,
                        rem = inout(reg) rem => _,
                        acc = out(vreg) _,
                        al = out(vreg) _,
                        ah = out(vreg) _,
                        bl = out(vreg) _,
                        bh = out(vreg) _,
                        p0 = out(vreg) _,
                        p1 = out(vreg) _,
                        p2 = out(vreg) _,
                        p3 = out(vreg) _,
                        hi = out(vreg) _,
                        nlo = out(vreg) _,
                        t0 = out(vreg) _,
                        t1 = out(vreg) _,
                        options(nostack)
                    );
                }

                acc = Interval::raw(Some((
                    Endpoint::from_bits(acc_pair[0] ^ SIGN),
                    Endpoint::from_bits(acc_pair[1]),
                )));
            }
        } else {
            for j in 0..count {
                acc = batch.mul_add(acc, ls[j], rs[j]);
            }
        }

        i += count;
    }

    while i < len {
        acc = batch.mul_add(acc, left[i], right[i]);
        i += 1;
    }

    acc
}

/// Register-resident NEON `f32` dot product preserving exact left-to-right
/// accumulation order with zero heap allocations.
pub(super) unsafe fn dot_f32_neon<F: EnclosureScalar>(
    batch: &Batch,
    left: &[Interval<F>],
    right: &[Interval<F>],
) -> Interval<F> {
    const SIGN: u32 = 1_u32 << 31;
    const MAG_MASK: u32 = !SIGN;
    const INF: u32 = 0x7f80_0000_u32;
    const BLOCK: usize = 64;

    #[repr(C, align(16))]
    struct DotBufF32 {
        a_lo: [u32; BLOCK],
        a_hi: [u32; BLOCK],
        b_lo: [u32; BLOCK],
        b_hi: [u32; BLOCK],
    }

    let len = left.len();
    let mut buf = DotBufF32 {
        a_lo: [0; BLOCK],
        a_hi: [0; BLOCK],
        b_lo: [0; BLOCK],
        b_hi: [0; BLOCK],
    };
    let mut acc = Interval::<F>::ZERO;
    let mut i = 0_usize;

    while i + 4 <= len {
        let count = ((len - i) & !3).min(BLOCK);
        let ls = &left[i..i + count];
        let rs = &right[i..i + count];
        let mut all_ok = !acc.is_empty();

        if all_ok {
            for j in 0..count {
                if let (Some((al, ah)), Some((bl, bh))) = (ls[j].bounds, rs[j].bounds) {
                    let al_b = al.to_bits() as u32;
                    let ah_b = ah.to_bits() as u32;
                    let bl_b = bl.to_bits() as u32;
                    let bh_b = bh.to_bits() as u32;

                    if (al_b & MAG_MASK) >= INF
                        || (ah_b & MAG_MASK) >= INF
                        || (bl_b & MAG_MASK) >= INF
                        || (bh_b & MAG_MASK) >= INF
                    {
                        all_ok = false;
                        break;
                    }

                    buf.a_lo[j] = al_b;
                    buf.a_hi[j] = ah_b;
                    buf.b_lo[j] = bl_b;
                    buf.b_hi[j] = bh_b;
                } else {
                    all_ok = false;
                    break;
                }
            }
        }

        if all_ok {
            if let Some((s_lo, s_hi)) = acc.bounds {
                let mut acc_pair = [s_lo.to_bits() as u32 ^ SIGN, s_hi.to_bits() as u32];
                let quads = count / 4;
                let p_al = buf.a_lo.as_ptr();
                let p_ah = buf.a_hi.as_ptr();
                let p_bl = buf.b_lo.as_ptr();
                let p_bh = buf.b_hi.as_ptr();
                let rem = quads;

                // SAFETY: `batch` holds FPCR upward rounding with gradual underflow;
                // all `count = 4 * quads` input intervals are finite; `acc_pair` holds
                // `[-lo, hi]` in 8 bytes; all buffers are 16-byte aligned and valid.
                unsafe {
                    asm!(
                        "ldr {acc:d}, [{acc_ptr}]",
                        "2:",
                        "ldr {al:q}, [{p_al}], #16",
                        "ldr {ah:q}, [{p_ah}], #16",
                        "ldr {bl:q}, [{p_bl}], #16",
                        "ldr {bh:q}, [{p_bh}], #16",
                        "fmul.4s {p0:v}, {al:v}, {bl:v}",
                        "fmul.4s {p1:v}, {al:v}, {bh:v}",
                        "fmul.4s {p2:v}, {ah:v}, {bl:v}",
                        "fmul.4s {p3:v}, {ah:v}, {bh:v}",
                        "fmax.4s {p0:v}, {p0:v}, {p1:v}",
                        "fmax.4s {p2:v}, {p2:v}, {p3:v}",
                        "fmax.4s {hi:v}, {p0:v}, {p2:v}",
                        "fneg.4s {al:v}, {al:v}",
                        "fneg.4s {ah:v}, {ah:v}",
                        "fmul.4s {p0:v}, {al:v}, {bl:v}",
                        "fmul.4s {p1:v}, {al:v}, {bh:v}",
                        "fmul.4s {p2:v}, {ah:v}, {bl:v}",
                        "fmul.4s {p3:v}, {ah:v}, {bh:v}",
                        "fmax.4s {p0:v}, {p0:v}, {p1:v}",
                        "fmax.4s {p2:v}, {p2:v}, {p3:v}",
                        "fmax.4s {nlo:v}, {p0:v}, {p2:v}",
                        "zip1.4s {t0:v}, {nlo:v}, {hi:v}",
                        "zip2.4s {t1:v}, {nlo:v}, {hi:v}",
                        "fadd.2s {acc:v}, {acc:v}, {t0:v}",
                        "ext.16b {t0:v}, {t0:v}, {t0:v}, #8",
                        "fadd.2s {acc:v}, {acc:v}, {t0:v}",
                        "fadd.2s {acc:v}, {acc:v}, {t1:v}",
                        "ext.16b {t1:v}, {t1:v}, {t1:v}, #8",
                        "fadd.2s {acc:v}, {acc:v}, {t1:v}",
                        "subs {rem}, {rem}, #1",
                        "b.ne 2b",
                        "str {acc:d}, [{acc_ptr}]",
                        acc_ptr = in(reg) acc_pair.as_mut_ptr(),
                        p_al = inout(reg) p_al => _,
                        p_ah = inout(reg) p_ah => _,
                        p_bl = inout(reg) p_bl => _,
                        p_bh = inout(reg) p_bh => _,
                        rem = inout(reg) rem => _,
                        acc = out(vreg) _,
                        al = out(vreg) _,
                        ah = out(vreg) _,
                        bl = out(vreg) _,
                        bh = out(vreg) _,
                        p0 = out(vreg) _,
                        p1 = out(vreg) _,
                        p2 = out(vreg) _,
                        p3 = out(vreg) _,
                        hi = out(vreg) _,
                        nlo = out(vreg) _,
                        t0 = out(vreg) _,
                        t1 = out(vreg) _,
                        options(nostack)
                    );
                }

                acc = Interval::raw(Some((
                    Endpoint::from_bits(u64::from(acc_pair[0] ^ SIGN)),
                    Endpoint::from_bits(u64::from(acc_pair[1])),
                )));
            }
        } else {
            for j in 0..count {
                acc = batch.mul_add(acc, ls[j], rs[j]);
            }
        }

        i += count;
    }

    while i < len {
        acc = batch.mul_add(acc, left[i], right[i]);
        i += 1;
    }

    acc
}

/// Register-blocked `1×4` NEON `f64` interval GEMM micro-kernel preserving
/// exact `k = 0..K` accumulation order with zero heap allocations.
pub(super) unsafe fn gemm_f64_neon<F: EnclosureScalar>(
    batch: &Batch,
    left: MatrixView<'_, Interval<F>>,
    right: MatrixView<'_, Interval<F>>,
    mut output: MatrixViewMut<'_, Interval<F>>,
) {
    const SIGN: u64 = 1_u64 << 63;
    const MAG_MASK: u64 = !SIGN;
    const INF: u64 = 0x7ff0_0000_0000_0000_u64;
    const KB: usize = 32;

    #[repr(C, align(16))]
    struct PanelF64 {
        a_lo: [u64; KB],
        a_hi: [u64; KB],
        b_lo01: [[u64; 2]; KB],
        b_hi01: [[u64; 2]; KB],
        b_lo23: [[u64; 2]; KB],
        b_hi23: [[u64; 2]; KB],
    }

    let m = left.nrows();
    let n = right.ncols();
    let k_dim = left.ncols();
    let mut panel = PanelF64 {
        a_lo: [0; KB],
        a_hi: [0; KB],
        b_lo01: [[0; 2]; KB],
        b_hi01: [[0; 2]; KB],
        b_lo23: [[0; 2]; KB],
        b_hi23: [[0; 2]; KB],
    };

    for r in 0..m {
        let mut c = 0_usize;

        while c + 4 <= n {
            let mut acc = [Interval::<F>::ZERO; 4];
            let mut k0 = 0_usize;

            while k0 < k_dim {
                let k_len = (k_dim - k0).min(KB);
                let mut all_ok = acc.iter().all(|iv| !iv.is_empty());

                if all_ok {
                    for kk in 0..k_len {
                        let k = k0 + kk;
                        let Some((al, ah)) = left[(r, k)].bounds else {
                            all_ok = false;
                            break;
                        };
                        let al_b = al.to_bits();
                        let ah_b = ah.to_bits();

                        if (al_b & MAG_MASK) >= INF || (ah_b & MAG_MASK) >= INF {
                            all_ok = false;
                            break;
                        }

                        panel.a_lo[kk] = al_b;
                        panel.a_hi[kk] = ah_b;

                        for j in 0..2 {
                            let Some((bl, bh)) = right[(k, c + j)].bounds else {
                                all_ok = false;
                                break;
                            };
                            let bl_b = bl.to_bits();
                            let bh_b = bh.to_bits();

                            if (bl_b & MAG_MASK) >= INF || (bh_b & MAG_MASK) >= INF {
                                all_ok = false;
                                break;
                            }

                            panel.b_lo01[kk][j] = bl_b;
                            panel.b_hi01[kk][j] = bh_b;
                        }

                        if !all_ok {
                            break;
                        }

                        for j in 0..2 {
                            let Some((bl, bh)) = right[(k, c + 2 + j)].bounds else {
                                all_ok = false;
                                break;
                            };
                            let bl_b = bl.to_bits();
                            let bh_b = bh.to_bits();

                            if (bl_b & MAG_MASK) >= INF || (bh_b & MAG_MASK) >= INF {
                                all_ok = false;
                                break;
                            }

                            panel.b_lo23[kk][j] = bl_b;
                            panel.b_hi23[kk][j] = bh_b;
                        }

                        if !all_ok {
                            break;
                        }
                    }
                }

                if all_ok {
                    let mut acc_soa = [0_u64; 8];

                    for j in 0..2 {
                        if let Some((lo, hi)) = acc[j].bounds {
                            acc_soa[j] = lo.to_bits() ^ SIGN;
                            acc_soa[2 + j] = hi.to_bits();
                        }

                        if let Some((lo, hi)) = acc[2 + j].bounds {
                            acc_soa[4 + j] = lo.to_bits() ^ SIGN;
                            acc_soa[6 + j] = hi.to_bits();
                        }
                    }

                    let p_al = panel.a_lo.as_ptr();
                    let p_ah = panel.a_hi.as_ptr();
                    let p_bl01 = panel.b_lo01.as_ptr();
                    let p_bh01 = panel.b_hi01.as_ptr();
                    let p_bl23 = panel.b_lo23.as_ptr();
                    let p_bh23 = panel.b_hi23.as_ptr();
                    let rem = k_len;

                    // SAFETY: `batch` holds FPCR upward rounding with gradual underflow;
                    // all `k_len` packed panel slices are finite and 16-byte aligned;
                    // `acc_soa` holds 4 aligned 16-byte vectors (`c01_nlo, c01_hi, c23_nlo, c23_hi`).
                    unsafe {
                        asm!(
                            "ldp {c0l:q}, {c0h:q}, [{acc_ptr}]",
                            "ldp {c1l:q}, {c1h:q}, [{acc_ptr}, #32]",
                            "2:",
                            "ld1r {{{al:v}.2d}}, [{p_al}], #8",
                            "ld1r {{{ah:v}.2d}}, [{p_ah}], #8",
                            "fneg.2d {nal:v}, {al:v}",
                            "fneg.2d {nah:v}, {ah:v}",
                            "ldr {bl:q}, [{p_bl01}], #16",
                            "ldr {bh:q}, [{p_bh01}], #16",
                            "fmul.2d {p0:v}, {al:v}, {bl:v}",
                            "fmul.2d {p1:v}, {al:v}, {bh:v}",
                            "fmul.2d {p2:v}, {ah:v}, {bl:v}",
                            "fmul.2d {p3:v}, {ah:v}, {bh:v}",
                            "fmax.2d {p0:v}, {p0:v}, {p1:v}",
                            "fmax.2d {p2:v}, {p2:v}, {p3:v}",
                            "fmax.2d {p0:v}, {p0:v}, {p2:v}",
                            "fadd.2d {c0h:v}, {c0h:v}, {p0:v}",
                            "fmul.2d {p0:v}, {nal:v}, {bl:v}",
                            "fmul.2d {p1:v}, {nal:v}, {bh:v}",
                            "fmul.2d {p2:v}, {nah:v}, {bl:v}",
                            "fmul.2d {p3:v}, {nah:v}, {bh:v}",
                            "fmax.2d {p0:v}, {p0:v}, {p1:v}",
                            "fmax.2d {p2:v}, {p2:v}, {p3:v}",
                            "fmax.2d {p0:v}, {p0:v}, {p2:v}",
                            "fadd.2d {c0l:v}, {c0l:v}, {p0:v}",
                            "ldr {bl:q}, [{p_bl23}], #16",
                            "ldr {bh:q}, [{p_bh23}], #16",
                            "fmul.2d {p0:v}, {al:v}, {bl:v}",
                            "fmul.2d {p1:v}, {al:v}, {bh:v}",
                            "fmul.2d {p2:v}, {ah:v}, {bl:v}",
                            "fmul.2d {p3:v}, {ah:v}, {bh:v}",
                            "fmax.2d {p0:v}, {p0:v}, {p1:v}",
                            "fmax.2d {p2:v}, {p2:v}, {p3:v}",
                            "fmax.2d {p0:v}, {p0:v}, {p2:v}",
                            "fadd.2d {c1h:v}, {c1h:v}, {p0:v}",
                            "fmul.2d {p0:v}, {nal:v}, {bl:v}",
                            "fmul.2d {p1:v}, {nal:v}, {bh:v}",
                            "fmul.2d {p2:v}, {nah:v}, {bl:v}",
                            "fmul.2d {p3:v}, {nah:v}, {bh:v}",
                            "fmax.2d {p0:v}, {p0:v}, {p1:v}",
                            "fmax.2d {p2:v}, {p2:v}, {p3:v}",
                            "fmax.2d {p0:v}, {p0:v}, {p2:v}",
                            "fadd.2d {c1l:v}, {c1l:v}, {p0:v}",
                            "subs {rem}, {rem}, #1",
                            "b.ne 2b",
                            "stp {c0l:q}, {c0h:q}, [{acc_ptr}]",
                            "stp {c1l:q}, {c1h:q}, [{acc_ptr}, #32]",
                            acc_ptr = in(reg) acc_soa.as_mut_ptr(),
                            p_al = inout(reg) p_al => _,
                            p_ah = inout(reg) p_ah => _,
                            p_bl01 = inout(reg) p_bl01 => _,
                            p_bh01 = inout(reg) p_bh01 => _,
                            p_bl23 = inout(reg) p_bl23 => _,
                            p_bh23 = inout(reg) p_bh23 => _,
                            rem = inout(reg) rem => _,
                            c0l = out(vreg) _,
                            c0h = out(vreg) _,
                            c1l = out(vreg) _,
                            c1h = out(vreg) _,
                            al = out(vreg) _,
                            ah = out(vreg) _,
                            nal = out(vreg) _,
                            nah = out(vreg) _,
                            bl = out(vreg) _,
                            bh = out(vreg) _,
                            p0 = out(vreg) _,
                            p1 = out(vreg) _,
                            p2 = out(vreg) _,
                            p3 = out(vreg) _,
                            options(nostack)
                        );
                    }

                    for j in 0..2 {
                        acc[j] = Interval::raw(Some((
                            Endpoint::from_bits(acc_soa[j] ^ SIGN),
                            Endpoint::from_bits(acc_soa[2 + j]),
                        )));
                        acc[2 + j] = Interval::raw(Some((
                            Endpoint::from_bits(acc_soa[4 + j] ^ SIGN),
                            Endpoint::from_bits(acc_soa[6 + j]),
                        )));
                    }
                } else {
                    for kk in 0..k_len {
                        let k = k0 + kk;
                        let a_rk = left[(r, k)];

                        for (j, slot) in acc.iter_mut().enumerate() {
                            *slot = batch.mul_add(*slot, a_rk, right[(k, c + j)]);
                        }
                    }
                }

                k0 += k_len;
            }

            for (j, &val) in acc.iter().enumerate() {
                output[(r, c + j)] = val;
            }

            c += 4;
        }

        // Tail columns (< 4 remaining).
        while c < n {
            let mut sum = Interval::ZERO;

            for k in 0..k_dim {
                sum = batch.mul_add(sum, left[(r, k)], right[(k, c)]);
            }

            output[(r, c)] = sum;
            c += 1;
        }
    }
}

/// Register-blocked `1×4` NEON `f32` interval GEMM micro-kernel preserving
/// exact `k = 0..K` accumulation order with zero heap allocations.
pub(super) unsafe fn gemm_f32_neon<F: EnclosureScalar>(
    batch: &Batch,
    left: MatrixView<'_, Interval<F>>,
    right: MatrixView<'_, Interval<F>>,
    mut output: MatrixViewMut<'_, Interval<F>>,
) {
    const SIGN: u32 = 1_u32 << 31;
    const MAG_MASK: u32 = !SIGN;
    const INF: u32 = 0x7f80_0000_u32;
    const KB: usize = 32;

    #[repr(C, align(16))]
    struct PanelF32 {
        a_lo: [u32; KB],
        a_hi: [u32; KB],
        b_lo: [[u32; 4]; KB],
        b_hi: [[u32; 4]; KB],
    }

    let m = left.nrows();
    let n = right.ncols();
    let k_dim = left.ncols();
    let mut panel = PanelF32 {
        a_lo: [0; KB],
        a_hi: [0; KB],
        b_lo: [[0; 4]; KB],
        b_hi: [[0; 4]; KB],
    };

    for r in 0..m {
        let mut c = 0_usize;

        while c + 4 <= n {
            let mut acc = [Interval::<F>::ZERO; 4];
            let mut k0 = 0_usize;

            while k0 < k_dim {
                let k_len = (k_dim - k0).min(KB);
                let mut all_ok = acc.iter().all(|iv| !iv.is_empty());

                if all_ok {
                    for kk in 0..k_len {
                        let k = k0 + kk;
                        let Some((al, ah)) = left[(r, k)].bounds else {
                            all_ok = false;
                            break;
                        };
                        let al_b = al.to_bits() as u32;
                        let ah_b = ah.to_bits() as u32;

                        if (al_b & MAG_MASK) >= INF || (ah_b & MAG_MASK) >= INF {
                            all_ok = false;
                            break;
                        }

                        panel.a_lo[kk] = al_b;
                        panel.a_hi[kk] = ah_b;

                        for j in 0..4 {
                            let Some((bl, bh)) = right[(k, c + j)].bounds else {
                                all_ok = false;
                                break;
                            };
                            let bl_b = bl.to_bits() as u32;
                            let bh_b = bh.to_bits() as u32;

                            if (bl_b & MAG_MASK) >= INF || (bh_b & MAG_MASK) >= INF {
                                all_ok = false;
                                break;
                            }

                            panel.b_lo[kk][j] = bl_b;
                            panel.b_hi[kk][j] = bh_b;
                        }

                        if !all_ok {
                            break;
                        }
                    }
                }

                if all_ok {
                    let mut acc_soa = [0_u32; 8];

                    for j in 0..4 {
                        if let Some((lo, hi)) = acc[j].bounds {
                            acc_soa[j] = lo.to_bits() as u32 ^ SIGN;
                            acc_soa[4 + j] = hi.to_bits() as u32;
                        }
                    }

                    let p_al = panel.a_lo.as_ptr();
                    let p_ah = panel.a_hi.as_ptr();
                    let p_bl = panel.b_lo.as_ptr();
                    let p_bh = panel.b_hi.as_ptr();
                    let rem = k_len;

                    // SAFETY: `batch` holds FPCR upward rounding with gradual underflow;
                    // all `k_len` packed panel slices are finite and 16-byte aligned.
                    unsafe {
                        asm!(
                            "ldp {cl:q}, {ch:q}, [{acc_ptr}]",
                            "2:",
                            "ld1r {{{al:v}.4s}}, [{p_al}], #4",
                            "ld1r {{{ah:v}.4s}}, [{p_ah}], #4",
                            "fneg.4s {nal:v}, {al:v}",
                            "fneg.4s {nah:v}, {ah:v}",
                            "ldr {bl:q}, [{p_bl}], #16",
                            "ldr {bh:q}, [{p_bh}], #16",
                            "fmul.4s {p0:v}, {al:v}, {bl:v}",
                            "fmul.4s {p1:v}, {al:v}, {bh:v}",
                            "fmul.4s {p2:v}, {ah:v}, {bl:v}",
                            "fmul.4s {p3:v}, {ah:v}, {bh:v}",
                            "fmax.4s {p0:v}, {p0:v}, {p1:v}",
                            "fmax.4s {p2:v}, {p2:v}, {p3:v}",
                            "fmax.4s {p0:v}, {p0:v}, {p2:v}",
                            "fadd.4s {ch:v}, {ch:v}, {p0:v}",
                            "fmul.4s {p0:v}, {nal:v}, {bl:v}",
                            "fmul.4s {p1:v}, {nal:v}, {bh:v}",
                            "fmul.4s {p2:v}, {nah:v}, {bl:v}",
                            "fmul.4s {p3:v}, {nah:v}, {bh:v}",
                            "fmax.4s {p0:v}, {p0:v}, {p1:v}",
                            "fmax.4s {p2:v}, {p2:v}, {p3:v}",
                            "fmax.4s {p0:v}, {p0:v}, {p2:v}",
                            "fadd.4s {cl:v}, {cl:v}, {p0:v}",
                            "subs {rem}, {rem}, #1",
                            "b.ne 2b",
                            "stp {cl:q}, {ch:q}, [{acc_ptr}]",
                            acc_ptr = in(reg) acc_soa.as_mut_ptr(),
                            p_al = inout(reg) p_al => _,
                            p_ah = inout(reg) p_ah => _,
                            p_bl = inout(reg) p_bl => _,
                            p_bh = inout(reg) p_bh => _,
                            rem = inout(reg) rem => _,
                            cl = out(vreg) _,
                            ch = out(vreg) _,
                            al = out(vreg) _,
                            ah = out(vreg) _,
                            nal = out(vreg) _,
                            nah = out(vreg) _,
                            bl = out(vreg) _,
                            bh = out(vreg) _,
                            p0 = out(vreg) _,
                            p1 = out(vreg) _,
                            p2 = out(vreg) _,
                            p3 = out(vreg) _,
                            options(nostack)
                        );
                    }

                    for j in 0..4 {
                        acc[j] = Interval::raw(Some((
                            Endpoint::from_bits(u64::from(acc_soa[j] ^ SIGN)),
                            Endpoint::from_bits(u64::from(acc_soa[4 + j])),
                        )));
                    }
                } else {
                    for kk in 0..k_len {
                        let k = k0 + kk;
                        let a_rk = left[(r, k)];

                        for (j, slot) in acc.iter_mut().enumerate() {
                            *slot = batch.mul_add(*slot, a_rk, right[(k, c + j)]);
                        }
                    }
                }

                k0 += k_len;
            }

            for (j, &val) in acc.iter().enumerate() {
                output[(r, c + j)] = val;
            }

            c += 4;
        }

        while c < n {
            let mut sum = Interval::ZERO;

            for k in 0..k_dim {
                sum = batch.mul_add(sum, left[(r, k)], right[(k, c)]);
            }

            output[(r, c)] = sum;
            c += 1;
        }
    }
}

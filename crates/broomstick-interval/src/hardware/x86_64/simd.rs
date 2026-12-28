//! Wide AVX2 / AVX-512F elementwise upward-rounding interval slice kernels for `x86_64`.

use core::arch::asm;

use super::super::{Batch, EnclosureScalar, Endpoint, Interval, OP_ADD, OP_MUL, OP_SUB, Operation};

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct ChunkF64Zmm {
    a_lo: [u64; 8],
    a_hi: [u64; 8],
    b_lo: [u64; 8],
    b_hi: [u64; 8],
    out_lo: [u64; 8],
    out_hi: [u64; 8],
}

#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct ChunkF64Ymm {
    a_lo: [u64; 4],
    a_hi: [u64; 4],
    b_lo: [u64; 4],
    b_hi: [u64; 4],
    out_lo: [u64; 4],
    out_hi: [u64; 4],
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct ChunkF32Zmm {
    a_lo: [u32; 16],
    a_hi: [u32; 16],
    b_lo: [u32; 16],
    b_hi: [u32; 16],
    out_lo: [u32; 16],
    out_hi: [u32; 16],
}

#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct ChunkF32Ymm {
    a_lo: [u32; 8],
    a_hi: [u32; 8],
    b_lo: [u32; 8],
    b_hi: [u32; 8],
    out_lo: [u32; 8],
    out_hi: [u32; 8],
}

impl ChunkF64Zmm {
    const fn zeroed() -> Self {
        Self {
            a_lo: [0; 8],
            a_hi: [0; 8],
            b_lo: [0; 8],
            b_hi: [0; 8],
            out_lo: [0; 8],
            out_hi: [0; 8],
        }
    }
}

impl ChunkF64Ymm {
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

impl ChunkF32Zmm {
    const fn zeroed() -> Self {
        Self {
            a_lo: [0; 16],
            a_hi: [0; 16],
            b_lo: [0; 16],
            b_hi: [0; 16],
            out_lo: [0; 16],
            out_hi: [0; 16],
        }
    }
}

impl ChunkF32Ymm {
    const fn zeroed() -> Self {
        Self {
            a_lo: [0; 8],
            a_hi: [0; 8],
            b_lo: [0; 8],
            b_hi: [0; 8],
            out_lo: [0; 8],
            out_hi: [0; 8],
        }
    }
}

macro_rules! impl_simd_elementwise {
    (
        $fn_name:ident,
        $feat:literal,
        $chunk_ty:ty,
        $lanes:expr,
        $u:ty,
        $sign:expr,
        $inf:expr,
        $reg_class:ident,
        $rmod:literal,
        $mov:literal,
        $bcast:literal,
        $xor:literal,
        $add:literal,
        $mul:literal,
        $div:literal,
        $max:literal,
        $o1:literal,
        $o2:literal,
        $o3:literal,
        $o4:literal,
        $o5:literal
    ) => {
        #[target_feature(enable = $feat)]
        pub(in crate::hardware) unsafe fn $fn_name<const OP: u8, F: EnclosureScalar>(
            batch: &Batch,
            left: &[Interval<F>],
            right: &[Interval<F>],
            output: &mut [Interval<F>],
        ) {
            const SIGN: $u = $sign;
            const MAG_MASK: $u = !$sign;
            const INF: $u = $inf;
            const W: usize = $lanes;
            const STRIPS: usize = 4;
            const BLOCK: usize = W * STRIPS;

            macro_rules! exec_strip {
                ($buf_expr:expr, $sign_ptr_expr:expr) => {
                    match OP {
                        OP_ADD => asm!(
                            concat!($mov, " {p0:", $rmod, "}, [{buf} + ", $o1, "]"),
                            concat!($add, " {p0:", $rmod, "}, {p0:", $rmod, "}, [{buf} + ", $o3, "]"),
                            concat!($mov, " [{buf} + ", $o5, "], {p0:", $rmod, "}"),
                            concat!($bcast, " {p2:", $rmod, "}, [{sign_ptr}]"),
                            concat!($mov, " {p0:", $rmod, "}, [{buf}]"),
                            concat!($mov, " {p1:", $rmod, "}, [{buf} + ", $o2, "]"),
                            concat!($xor, " {p0:", $rmod, "}, {p0:", $rmod, "}, {p2:", $rmod, "}"),
                            concat!($xor, " {p1:", $rmod, "}, {p1:", $rmod, "}, {p2:", $rmod, "}"),
                            concat!($add, " {p0:", $rmod, "}, {p0:", $rmod, "}, {p1:", $rmod, "}"),
                            concat!($xor, " {p0:", $rmod, "}, {p0:", $rmod, "}, {p2:", $rmod, "}"),
                            concat!($mov, " [{buf} + ", $o4, "], {p0:", $rmod, "}"),
                            buf = in(reg) $buf_expr,
                            sign_ptr = in(reg) $sign_ptr_expr,
                            p0 = out($reg_class) _,
                            p1 = out($reg_class) _,
                            p2 = out($reg_class) _,
                            options(nostack, preserves_flags)
                        ),
                        OP_SUB => asm!(
                            concat!($bcast, " {p2:", $rmod, "}, [{sign_ptr}]"),
                            concat!($mov, " {p0:", $rmod, "}, [{buf} + ", $o1, "]"),
                            concat!($mov, " {p1:", $rmod, "}, [{buf} + ", $o2, "]"),
                            concat!($xor, " {p1:", $rmod, "}, {p1:", $rmod, "}, {p2:", $rmod, "}"),
                            concat!($add, " {p0:", $rmod, "}, {p0:", $rmod, "}, {p1:", $rmod, "}"),
                            concat!($mov, " [{buf} + ", $o5, "], {p0:", $rmod, "}"),
                            concat!($mov, " {p0:", $rmod, "}, [{buf}]"),
                            concat!($xor, " {p0:", $rmod, "}, {p0:", $rmod, "}, {p2:", $rmod, "}"),
                            concat!($add, " {p0:", $rmod, "}, {p0:", $rmod, "}, [{buf} + ", $o3, "]"),
                            concat!($xor, " {p0:", $rmod, "}, {p0:", $rmod, "}, {p2:", $rmod, "}"),
                            concat!($mov, " [{buf} + ", $o4, "], {p0:", $rmod, "}"),
                            buf = in(reg) $buf_expr,
                            sign_ptr = in(reg) $sign_ptr_expr,
                            p0 = out($reg_class) _,
                            p1 = out($reg_class) _,
                            p2 = out($reg_class) _,
                            options(nostack, preserves_flags)
                        ),
                        OP_MUL => asm!(
                            concat!($mov, " {al:", $rmod, "}, [{buf}]"),
                            concat!($mov, " {ah:", $rmod, "}, [{buf} + ", $o1, "]"),
                            concat!($mul, " {p0:", $rmod, "}, {al:", $rmod, "}, [{buf} + ", $o2, "]"),
                            concat!($mul, " {p1:", $rmod, "}, {al:", $rmod, "}, [{buf} + ", $o3, "]"),
                            concat!($mul, " {p2:", $rmod, "}, {ah:", $rmod, "}, [{buf} + ", $o2, "]"),
                            concat!($mul, " {p3:", $rmod, "}, {ah:", $rmod, "}, [{buf} + ", $o3, "]"),
                            concat!($max, " {p0:", $rmod, "}, {p0:", $rmod, "}, {p1:", $rmod, "}"),
                            concat!($max, " {p2:", $rmod, "}, {p2:", $rmod, "}, {p3:", $rmod, "}"),
                            concat!($max, " {p0:", $rmod, "}, {p0:", $rmod, "}, {p2:", $rmod, "}"),
                            concat!($mov, " [{buf} + ", $o5, "], {p0:", $rmod, "}"),
                            concat!($bcast, " {p0:", $rmod, "}, [{sign_ptr}]"),
                            concat!($xor, " {al:", $rmod, "}, {al:", $rmod, "}, {p0:", $rmod, "}"),
                            concat!($xor, " {ah:", $rmod, "}, {ah:", $rmod, "}, {p0:", $rmod, "}"),
                            concat!($mul, " {p1:", $rmod, "}, {al:", $rmod, "}, [{buf} + ", $o2, "]"),
                            concat!($mul, " {p2:", $rmod, "}, {al:", $rmod, "}, [{buf} + ", $o3, "]"),
                            concat!($max, " {p1:", $rmod, "}, {p1:", $rmod, "}, {p2:", $rmod, "}"),
                            concat!($mul, " {p2:", $rmod, "}, {ah:", $rmod, "}, [{buf} + ", $o2, "]"),
                            concat!($mul, " {p3:", $rmod, "}, {ah:", $rmod, "}, [{buf} + ", $o3, "]"),
                            concat!($max, " {p2:", $rmod, "}, {p2:", $rmod, "}, {p3:", $rmod, "}"),
                            concat!($max, " {p1:", $rmod, "}, {p1:", $rmod, "}, {p2:", $rmod, "}"),
                            concat!($xor, " {p1:", $rmod, "}, {p1:", $rmod, "}, {p0:", $rmod, "}"),
                            concat!($mov, " [{buf} + ", $o4, "], {p1:", $rmod, "}"),
                            buf = in(reg) $buf_expr,
                            sign_ptr = in(reg) $sign_ptr_expr,
                            al = out($reg_class) _,
                            ah = out($reg_class) _,
                            p0 = out($reg_class) _,
                            p1 = out($reg_class) _,
                            p2 = out($reg_class) _,
                            p3 = out($reg_class) _,
                            options(nostack, preserves_flags)
                        ),
                        _ => asm!(
                            concat!($mov, " {al:", $rmod, "}, [{buf}]"),
                            concat!($mov, " {ah:", $rmod, "}, [{buf} + ", $o1, "]"),
                            concat!($div, " {p0:", $rmod, "}, {al:", $rmod, "}, [{buf} + ", $o2, "]"),
                            concat!($div, " {p1:", $rmod, "}, {al:", $rmod, "}, [{buf} + ", $o3, "]"),
                            concat!($div, " {p2:", $rmod, "}, {ah:", $rmod, "}, [{buf} + ", $o2, "]"),
                            concat!($div, " {p3:", $rmod, "}, {ah:", $rmod, "}, [{buf} + ", $o3, "]"),
                            concat!($max, " {p0:", $rmod, "}, {p0:", $rmod, "}, {p1:", $rmod, "}"),
                            concat!($max, " {p2:", $rmod, "}, {p2:", $rmod, "}, {p3:", $rmod, "}"),
                            concat!($max, " {p0:", $rmod, "}, {p0:", $rmod, "}, {p2:", $rmod, "}"),
                            concat!($mov, " [{buf} + ", $o5, "], {p0:", $rmod, "}"),
                            concat!($bcast, " {p0:", $rmod, "}, [{sign_ptr}]"),
                            concat!($xor, " {al:", $rmod, "}, {al:", $rmod, "}, {p0:", $rmod, "}"),
                            concat!($xor, " {ah:", $rmod, "}, {ah:", $rmod, "}, {p0:", $rmod, "}"),
                            concat!($div, " {p1:", $rmod, "}, {al:", $rmod, "}, [{buf} + ", $o2, "]"),
                            concat!($div, " {p2:", $rmod, "}, {al:", $rmod, "}, [{buf} + ", $o3, "]"),
                            concat!($max, " {p1:", $rmod, "}, {p1:", $rmod, "}, {p2:", $rmod, "}"),
                            concat!($div, " {p2:", $rmod, "}, {ah:", $rmod, "}, [{buf} + ", $o2, "]"),
                            concat!($div, " {p3:", $rmod, "}, {ah:", $rmod, "}, [{buf} + ", $o3, "]"),
                            concat!($max, " {p2:", $rmod, "}, {p2:", $rmod, "}, {p3:", $rmod, "}"),
                            concat!($max, " {p1:", $rmod, "}, {p1:", $rmod, "}, {p2:", $rmod, "}"),
                            concat!($xor, " {p1:", $rmod, "}, {p1:", $rmod, "}, {p0:", $rmod, "}"),
                            concat!($mov, " [{buf} + ", $o4, "], {p1:", $rmod, "}"),
                            buf = in(reg) $buf_expr,
                            sign_ptr = in(reg) $sign_ptr_expr,
                            al = out($reg_class) _,
                            ah = out($reg_class) _,
                            p0 = out($reg_class) _,
                            p1 = out($reg_class) _,
                            p2 = out($reg_class) _,
                            p3 = out($reg_class) _,
                            options(nostack, preserves_flags)
                        ),
                    }
                };
            }

            let op = Operation::from_code(OP);
            let len = output.len();
            let mut i = 0_usize;
            let mut chunks = [<$chunk_ty>::zeroed(); STRIPS];
            let mut strip_ok = [false; STRIPS];
            let sign_val: $u = SIGN;
            let sign_ptr = &raw const sign_val;

            while i + BLOCK <= len {
                let ls = &left[i..i + BLOCK];
                let rs = &right[i..i + BLOCK];
                let os = &mut output[i..i + BLOCK];

                // Phase 1: gather 4 strips into aligned stack buffers so scalar
                // writes drain before wide vector loads (avoiding store-to-load stalls).
                for s in 0..STRIPS {
                    let base = s * W;
                    let c = &mut chunks[s];
                    let mut ok = true;

                    for j in 0..W {
                        if let (Some((al, ah)), Some((bl, bh))) =
                            (ls[base + j].bounds, rs[base + j].bounds)
                        {
                            let al_b = al.to_bits() as $u;
                            let ah_b = ah.to_bits() as $u;
                            let bl_b = bl.to_bits() as $u;
                            let bh_b = bh.to_bits() as $u;

                            if (al_b & MAG_MASK) >= INF
                                || (ah_b & MAG_MASK) >= INF
                                || (bl_b & MAG_MASK) >= INF
                                || (bh_b & MAG_MASK) >= INF
                            {
                                ok = false;
                                break;
                            }

                            c.a_lo[j] = al_b;
                            c.a_hi[j] = ah_b;
                            c.b_lo[j] = bl_b;
                            c.b_hi[j] = bh_b;
                        } else {
                            ok = false;
                            break;
                        }
                    }

                    strip_ok[s] = ok;
                }

                // Phase 2: execute wide hardware upward-rounding vector kernels back-to-back.
                for s in 0..STRIPS {
                    if !strip_ok[s] {
                        continue;
                    }

                    let buf = (&raw mut chunks[s]).cast::<u8>();

                    // SAFETY: `batch` guarantees MXCSR upward rounding with gradual
                    // underflow; all `W` lanes in strip `s` are finite binary encodings
                    // (and for Div, `checked_div_into` excluded zero divisors); `chunks[s]`
                    // is naturally aligned for `$mov` and accessed purely as opaque bits.
                    unsafe {
                        exec_strip!(buf, sign_ptr);
                    }
                }

                // Phase 3: scatter 4 completed strips back to `output`.
                for s in 0..STRIPS {
                    let base = s * W;

                    if strip_ok[s] {
                        let c = &chunks[s];

                        for j in 0..W {
                            os[base + j] = Interval::raw(Some((
                                Endpoint::from_bits(u64::from(c.out_lo[j])),
                                Endpoint::from_bits(u64::from(c.out_hi[j])),
                            )));
                        }
                    } else {
                        for j in 0..W {
                            os[base + j] = Interval::raw(
                                ls[base + j]
                                    .bounds
                                    .zip(rs[base + j].bounds)
                                    .map(|(a, b)| batch.calculate(a, b, op)),
                            );
                        }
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
                    if let (Some((al, ah)), Some((bl, bh))) = (ls[j].bounds, rs[j].bounds) {
                        let al_b = al.to_bits() as $u;
                        let ah_b = ah.to_bits() as $u;
                        let bl_b = bl.to_bits() as $u;
                        let bh_b = bh.to_bits() as $u;

                        if (al_b & MAG_MASK) >= INF
                            || (ah_b & MAG_MASK) >= INF
                            || (bl_b & MAG_MASK) >= INF
                            || (bh_b & MAG_MASK) >= INF
                        {
                            all_ok = false;
                            break;
                        }

                        c.a_lo[j] = al_b;
                        c.a_hi[j] = ah_b;
                        c.b_lo[j] = bl_b;
                        c.b_hi[j] = bh_b;
                    } else {
                        all_ok = false;
                        break;
                    }
                }

                if !all_ok {
                    for j in 0..W {
                        os[j] = Interval::raw(
                            ls[j]
                                .bounds
                                .zip(rs[j].bounds)
                                .map(|(a, b)| batch.calculate(a, b, op)),
                        );
                    }

                    i += W;
                    continue;
                }

                let buf = (&raw mut chunks[0]).cast::<u8>();

                // SAFETY: same preconditions as the 4-strip loop above.
                unsafe {
                    exec_strip!(buf, sign_ptr);
                }

                let c = &chunks[0];

                for j in 0..W {
                    os[j] = Interval::raw(Some((
                        Endpoint::from_bits(u64::from(c.out_lo[j])),
                        Endpoint::from_bits(u64::from(c.out_hi[j])),
                    )));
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

impl_simd_elementwise!(
    elementwise_f64_avx512,
    "avx512f",
    ChunkF64Zmm,
    8,
    u64,
    1_u64 << 63,
    0x7ff0_0000_0000_0000_u64,
    zmm_reg,
    "z",
    "vmovdqa64",
    "vpbroadcastq",
    "vpxorq",
    "vaddpd",
    "vmulpd",
    "vdivpd",
    "vmaxpd",
    "64",
    "128",
    "192",
    "256",
    "320"
);

impl_simd_elementwise!(
    elementwise_f64_avx2,
    "avx2",
    ChunkF64Ymm,
    4,
    u64,
    1_u64 << 63,
    0x7ff0_0000_0000_0000_u64,
    ymm_reg,
    "y",
    "vmovdqa",
    "vpbroadcastq",
    "vpxor",
    "vaddpd",
    "vmulpd",
    "vdivpd",
    "vmaxpd",
    "32",
    "64",
    "96",
    "128",
    "160"
);

impl_simd_elementwise!(
    elementwise_f32_avx512,
    "avx512f",
    ChunkF32Zmm,
    16,
    u32,
    1_u32 << 31,
    0x7f80_0000_u32,
    zmm_reg,
    "z",
    "vmovdqa32",
    "vpbroadcastd",
    "vpxord",
    "vaddps",
    "vmulps",
    "vdivps",
    "vmaxps",
    "64",
    "128",
    "192",
    "256",
    "320"
);

impl_simd_elementwise!(
    elementwise_f32_avx2,
    "avx2",
    ChunkF32Ymm,
    8,
    u32,
    1_u32 << 31,
    0x7f80_0000_u32,
    ymm_reg,
    "y",
    "vmovdqa",
    "vpbroadcastd",
    "vpxor",
    "vaddps",
    "vmulps",
    "vdivps",
    "vmaxps",
    "32",
    "64",
    "96",
    "128",
    "160"
);

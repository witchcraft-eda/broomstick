//! Hand-tuned `aarch64` ARM NEON `f64` elementary kernels (`exp`, `ln`,
//! `sin_cos`, `tanh`) preserving 100% bit-for-bit cross-ISA parity with
//! [`broomstick_core::math`].
//!
//! Key microarchitectural techniques for Apple Silicon / AArch64 NEON:
//! - Pack **multiplier** constants (`c1, c3, c5, ...`) in pairs into `float64x2_t`
//!   registers accessed exclusively via indexed `fmla.2d Vd, Vn, Vm.d[lane]` /
//!   `fmls.2d` (`vfmaq_laneq_f64` / `vfmsq_laneq_f64`) without `vdupq_laneq_f64`,
//!   so LLVM LICM never re-expands packed pairs into duplicate splat registers.
//! - Load **all** vector constants through an opaque `black_box(&TABLE)`
//!   reference **inside** each outer loop immediately before the call-free inner
//!   loop, preventing LICM from hoisting constants across cold `bl` edge handlers
//!   under AAPCS64.
//! - Process `4` `f64`s (`2 × f64x2`) per inner-loop iteration in `ln_f64`,
//!   `sin_cos_f64`, and `tanh_f64` so zero inputs need reloading and live
//!   registers stay cleanly below 32 with zero stack spills.
//! - 5-instruction bit-exact integer-carry `frexp_sqrt2` (zero comparisons,
//!   zero selects, only 2 constants).
//! - 4-instruction 4-element `hi32` range checks via `uzp2.4s` + `umaxv.4s`.
//! - 10-instruction `fcvtzs.2d` trig quadrant reconstruction with zero magic
//!   rounding constants.
//! - 1024-element L1-tiled call-free `exp(2|x|)` + batched vectorized 2-pair
//!   `|x| <= 0.6` Padé patch for `tanh_f64` using register-resident `u64`
//!   per-`f64x2` lane bitmasks (`uminp.4s`), eliminating both mixed-regime
//!   branch mispredictions and redundant Padé work.
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::aarch64::*;
use core::hint::black_box;

use super::scalar;

const LN2_HI_F64: f64 = f64::from_bits(0x3fe6_2e42_fefa_3800);
const LN2_LO_F64: f64 = f64::from_bits(0x3d2e_f357_93c7_6730);
const LOG2_E_F64: f64 = core::f64::consts::LOG2_E;
const EXP2_BIAS_F64: f64 = 4_503_599_627_371_519.0; // 2^52 + 1023
const PIO2_1_F64: f64 = f64::from_bits(0x3ff9_21fb_5440_0000);
const PIO2_2_F64: f64 = f64::from_bits(0x3dd0_b461_1a60_0000);
const PIO2_3_F64: f64 = f64::from_bits(0x3ba3_198a_2e03_7073);
const FRAC_2_PI_F64: f64 = core::f64::consts::FRAC_2_PI;

// Exact bit-carry constants for `frexp_sqrt2` on positive normal f64:
// `SQRT_2.to_bits() = 0x3ff6_a09e_667f_3bcd`, so `M_BASE = (1022 << 52) + frac(SQRT_2) + 1`.
const FREXP_M_BASE_S64: i64 = 0x3fe6_a09e_667f_3bce_u64 as i64;
const FREXP_MANT_MASK_S64: i64 = 0x000f_ffff_ffff_ffff_u64 as i64;

// Upper 32-bit IEEE-754 thresholds for `hi32` fast-path checks:
const EXP_LIMIT_HI32: u32 = 0x4086_2000; // |x| < 708.0
const TRIG_LIMIT_HI32: u32 = 0x4120_0000; // |x| < 524_288.0
const TANH_SAT_HI32: u32 = 0x4034_0000; // |x| < 20.0
const TANH_SMALL_HI32: u32 = 0x3fe3_3333; // 0.6.to_bits() >> 32 == 0x3fe3_3333
const LN_MIN_POS_HI32: u32 = 0x0010_0000; // f64::MIN_POSITIVE hi32
const LN_SPAN_HI32: u32 = 0x7fe0_0000; // +inf hi32 - MIN_POSITIVE hi32

/// Constant table for `exp_f64` and `tanh_f64` (`12` 128-bit registers total).
#[repr(align(64))]
struct ExpConsts {
    k_hl: [f64; 2],    // [LOG2_E, LN2_HI]
    k_lo_c1: [f64; 2], // [LN2_LO, 1/6]
    c35: [f64; 2],     // [1/120, 1/5040]
    c79: [f64; 2],     // [1/362880, 1/39916800]
    cbd: [f64; 2],     // [1/6227020800, 1/1307674368000]
    c2: [f64; 2],
    c4: [f64; 2],
    c6: [f64; 2],
    c8: [f64; 2],
    ca: [f64; 2],
    cc: [f64; 2],
    bias: [f64; 2],
}

static EXP_CONSTS: ExpConsts = ExpConsts {
    k_hl: [LOG2_E_F64, LN2_HI_F64],
    k_lo_c1: [LN2_LO_F64, 1.0 / 6.0],
    c35: [1.0 / 120.0, 1.0 / 5_040.0],
    c79: [1.0 / 362_880.0, 1.0 / 39_916_800.0],
    cbd: [1.0 / 6_227_020_800.0, 1.0 / 1_307_674_368_000.0],
    c2: [1.0 / 24.0; 2],
    c4: [1.0 / 720.0; 2],
    c6: [1.0 / 40_320.0; 2],
    c8: [1.0 / 3_628_800.0; 2],
    ca: [1.0 / 479_001_600.0; 2],
    cc: [1.0 / 87_178_291_200.0; 2],
    bias: [EXP2_BIAS_F64; 2],
};

/// Constant table for `ln_f64` (`11` 128-bit registers total).
#[repr(align(64))]
struct LnConsts {
    c13: [f64; 2],   // [1/5, 1/9]
    c57: [f64; 2],   // [1/13, 1/17]
    c9_lo: [f64; 2], // [1/21, LN2_LO]
    c0: [f64; 2],
    c2: [f64; 2],
    c4: [f64; 2],
    c6: [f64; 2],
    c8: [f64; 2],
    ln2_hi: [f64; 2],
    m_base: [i64; 2],
    mant_mask: [i64; 2],
}

static LN_CONSTS: LnConsts = LnConsts {
    c13: [1.0 / 5.0, 1.0 / 9.0],
    c57: [1.0 / 13.0, 1.0 / 17.0],
    c9_lo: [1.0 / 21.0, LN2_LO_F64],
    c0: [1.0 / 3.0; 2],
    c2: [1.0 / 7.0; 2],
    c4: [1.0 / 11.0; 2],
    c6: [1.0 / 15.0; 2],
    c8: [1.0 / 19.0; 2],
    ln2_hi: [LN2_HI_F64; 2],
    m_base: [FREXP_M_BASE_S64; 2],
    mant_mask: [FREXP_MANT_MASK_S64; 2],
};

/// Constant table for `sin_cos_f64` (`14` 128-bit registers total).
#[repr(align(64))]
struct SinCosConsts {
    tk1: [f64; 2], // [FRAC_2_PI, PIO2_1]
    tk2: [f64; 2], // [PIO2_2, PIO2_3]
    s13: [f64; 2], // [1/120, 1/362880]
    s57: [f64; 2], // [1/6227020800, 1/355687428096000]
    c13: [f64; 2], // [-1/720, -1/3628800]
    c56: [f64; 2], // [-1/87178291200, 1/20922789888000]
    s0: [f64; 2],
    s2: [f64; 2],
    s4: [f64; 2],
    s6: [f64; 2],
    c0: [f64; 2],
    c2: [f64; 2],
    c4: [f64; 2],
    sign_mask: [u64; 2],
}

static SINCOS_CONSTS: SinCosConsts = SinCosConsts {
    tk1: [FRAC_2_PI_F64, PIO2_1_F64],
    tk2: [PIO2_2_F64, PIO2_3_F64],
    s13: [1.0 / 120.0, 1.0 / 362_880.0],
    s57: [1.0 / 6_227_020_800.0, 1.0 / 355_687_428_096_000.0],
    c13: [-1.0 / 720.0, -1.0 / 3_628_800.0],
    c56: [-1.0 / 87_178_291_200.0, 1.0 / 20_922_789_888_000.0],
    s0: [-1.0 / 6.0; 2],
    s2: [-1.0 / 5_040.0; 2],
    s4: [-1.0 / 39_916_800.0; 2],
    s6: [-1.0 / 1_307_674_368_000.0; 2],
    c0: [1.0 / 24.0; 2],
    c2: [1.0 / 40_320.0; 2],
    c4: [1.0 / 479_001_600.0; 2],
    sign_mask: [1_u64 << 63; 2],
};

#[inline(always)]
fn load_f64x2(p: &[f64; 2]) -> float64x2_t {
    // SAFETY: `p` holds 2 `f64`s.
    unsafe { vld1q_f64(p.as_ptr()) }
}

#[inline(always)]
fn load_s64x2(p: &[i64; 2]) -> int64x2_t {
    // SAFETY: `p` holds 2 `i64`s.
    unsafe { vld1q_s64(p.as_ptr()) }
}

#[inline(always)]
fn load_u64x2(p: &[u64; 2]) -> uint64x2_t {
    // SAFETY: `p` holds 2 `u64`s.
    unsafe { vld1q_u64(p.as_ptr()) }
}

/// Extract the 4 high 32-bit IEEE-754 words of `(a, b)` on little-endian AArch64.
#[inline(always)]
fn hi32_pair(a: float64x2_t, b: float64x2_t) -> uint32x4_t {
    // SAFETY: NEON is mandatory on AArch64.
    unsafe {
        let au = vreinterpretq_u32_f64(a);
        let bu = vreinterpretq_u32_f64(b);

        if cfg!(target_endian = "little") {
            vuzp2q_u32(au, bu)
        } else {
            vuzp1q_u32(au, bu)
        }
    }
}

/// Returns `true` iff all 8 `f64`s in `[x0, x1, x2, x3]` are finite with `|x| < limit_hi32`.
#[inline(always)]
fn all8_abs_lt_hi32(
    x0: float64x2_t,
    x1: float64x2_t,
    x2: float64x2_t,
    x3: float64x2_t,
    limit_hi32: u32,
) -> bool {
    // SAFETY: NEON is mandatory on AArch64.
    unsafe {
        let sign32 = vdupq_n_u32(0x8000_0000);
        let h01 = vbicq_u32(hi32_pair(x0, x1), sign32);
        let h23 = vbicq_u32(hi32_pair(x2, x3), sign32);
        let mx = vmaxq_u32(h01, h23);

        vmaxvq_u32(mx) < limit_hi32
    }
}

/// Returns `true` iff all 4 `f64`s in `[x0, x1]` are finite with `|x| < limit_hi32`.
#[inline(always)]
fn all4_abs_lt_hi32(x0: float64x2_t, x1: float64x2_t, limit_hi32: u32) -> bool {
    // SAFETY: NEON is mandatory on AArch64.
    unsafe {
        let sign32 = vdupq_n_u32(0x8000_0000);
        let h01 = vbicq_u32(hi32_pair(x0, x1), sign32);

        vmaxvq_u32(h01) < limit_hi32
    }
}

/// Returns `true` iff all 4 `f64`s in `[x0, x1]` lie in `[MIN_POSITIVE, MAX]`.
#[inline(always)]
fn all4_pos_normal(x0: float64x2_t, x1: float64x2_t) -> bool {
    // SAFETY: NEON is mandatory on AArch64.
    unsafe {
        let min_pos = vdupq_n_u32(LN_MIN_POS_HI32);
        let h01 = vsubq_u32(hi32_pair(x0, x1), min_pos);

        vmaxvq_u32(h01) < LN_SPAN_HI32
    }
}

// ============================================================================
// exp_f64: 12 constant regs (0 dups, 0 spills) + 2x2 lockstep NEON
// ============================================================================

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn exp_core_x2(
    x0: float64x2_t,
    x1: float64x2_t,
    k_hl: float64x2_t,
    k_lo_c1: float64x2_t,
    c35: float64x2_t,
    c79: float64x2_t,
    cbd: float64x2_t,
    c2: float64x2_t,
    c4: float64x2_t,
    c6: float64x2_t,
    c8: float64x2_t,
    ca: float64x2_t,
    cc: float64x2_t,
    bias: float64x2_t,
) -> (float64x2_t, float64x2_t) {
    // SAFETY: NEON is mandatory on AArch64.
    unsafe {
        let k0 = vrndnq_f64(vmulq_laneq_f64::<0>(x0, k_hl));
        let k1 = vrndnq_f64(vmulq_laneq_f64::<0>(x1, k_hl));

        let r0 = vfmsq_laneq_f64::<0>(vfmsq_laneq_f64::<1>(x0, k0, k_hl), k0, k_lo_c1);
        let r1 = vfmsq_laneq_f64::<0>(vfmsq_laneq_f64::<1>(x1, k1, k_hl), k1, k_lo_c1);

        let r2_0 = vmulq_f64(r0, r0);
        let r2_1 = vmulq_f64(r1, r1);
        let r4_0 = vmulq_f64(r2_0, r2_0);
        let r4_1 = vmulq_f64(r2_1, r2_1);

        let half = vdupq_n_f64(0.5);
        let p01_0 = vfmaq_laneq_f64::<1>(half, r0, k_lo_c1);
        let p01_1 = vfmaq_laneq_f64::<1>(half, r1, k_lo_c1);
        let p23_0 = vfmaq_laneq_f64::<0>(c2, r0, c35);
        let p23_1 = vfmaq_laneq_f64::<0>(c2, r1, c35);
        let q0_0 = vfmaq_f64(p01_0, r2_0, p23_0);
        let q0_1 = vfmaq_f64(p01_1, r2_1, p23_1);

        let p45_0 = vfmaq_laneq_f64::<1>(c4, r0, c35);
        let p45_1 = vfmaq_laneq_f64::<1>(c4, r1, c35);
        let p67_0 = vfmaq_laneq_f64::<0>(c6, r0, c79);
        let p67_1 = vfmaq_laneq_f64::<0>(c6, r1, c79);
        let q1_0 = vfmaq_f64(p45_0, r2_0, p67_0);
        let q1_1 = vfmaq_f64(p45_1, r2_1, p67_1);
        let q_lo_0 = vfmaq_f64(q0_0, r4_0, q1_0);
        let q_lo_1 = vfmaq_f64(q0_1, r4_1, q1_1);

        let p89_0 = vfmaq_laneq_f64::<1>(c8, r0, c79);
        let p89_1 = vfmaq_laneq_f64::<1>(c8, r1, c79);
        let pab_0 = vfmaq_laneq_f64::<0>(ca, r0, cbd);
        let pab_1 = vfmaq_laneq_f64::<0>(ca, r1, cbd);
        let q2_0 = vfmaq_f64(p89_0, r2_0, pab_0);
        let q2_1 = vfmaq_f64(p89_1, r2_1, pab_1);

        let pcd_0 = vfmaq_laneq_f64::<1>(cc, r0, cbd);
        let pcd_1 = vfmaq_laneq_f64::<1>(cc, r1, cbd);
        let q_hi_0 = vfmaq_f64(q2_0, r4_0, pcd_0);
        let q_hi_1 = vfmaq_f64(q2_1, r4_1, pcd_1);

        let r8_0 = vmulq_f64(r4_0, r4_0);
        let r8_1 = vmulq_f64(r4_1, r4_1);
        let p0 = vfmaq_f64(r0, r2_0, vfmaq_f64(q_lo_0, r8_0, q_hi_0));
        let p1 = vfmaq_f64(r1, r2_1, vfmaq_f64(q_lo_1, r8_1, q_hi_1));

        let one = vdupq_n_f64(1.0);
        let s0 = vreinterpretq_f64_u64(vshlq_n_u64::<52>(vreinterpretq_u64_f64(vaddq_f64(
            k0, bias,
        ))));
        let s1 = vreinterpretq_f64_u64(vshlq_n_u64::<52>(vreinterpretq_u64_f64(vaddq_f64(
            k1, bias,
        ))));

        (
            vmulq_f64(vaddq_f64(one, p0), s0),
            vmulq_f64(vaddq_f64(one, p1), s1),
        )
    }
}

#[cold]
#[inline(never)]
fn exp_edge_slice_f64(src: &[f64], dst: &mut [f64]) {
    for (&s, d) in src.iter().zip(dst) {
        *d = scalar::exp_edge_f64(s);
    }
}

#[inline]
pub(super) fn exp_f64(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len());

    let (src8, src_rem) = src.as_chunks::<8>();
    let (dst8, dst_rem) = dst.as_chunks_mut::<8>();
    let n8 = src8.len();
    assert_eq!(n8, dst8.len());

    let mut idx = 0;

    while idx < n8 {
        let t = black_box(&EXP_CONSTS);
        let k_hl = load_f64x2(&t.k_hl);
        let k_lo_c1 = load_f64x2(&t.k_lo_c1);
        let c35 = load_f64x2(&t.c35);
        let c79 = load_f64x2(&t.c79);
        let cbd = load_f64x2(&t.cbd);
        let c2 = load_f64x2(&t.c2);
        let c4 = load_f64x2(&t.c4);
        let c6 = load_f64x2(&t.c6);
        let c8 = load_f64x2(&t.c8);
        let ca = load_f64x2(&t.ca);
        let cc = load_f64x2(&t.cc);
        let bias = load_f64x2(&t.bias);

        while idx < n8 {
            let sc = &src8[idx];
            let dc = &mut dst8[idx];

            // SAFETY: `sc` holds 8 `f64`s.
            let (x0, x1, x2, x3) = unsafe {
                let p = sc.as_ptr();
                (
                    vld1q_f64(p),
                    vld1q_f64(p.add(2)),
                    vld1q_f64(p.add(4)),
                    vld1q_f64(p.add(6)),
                )
            };

            if !all8_abs_lt_hi32(x0, x1, x2, x3, EXP_LIMIT_HI32) {
                break;
            }

            let (y0, y1) = exp_core_x2(
                x0, x1, k_hl, k_lo_c1, c35, c79, cbd, c2, c4, c6, c8, ca, cc, bias,
            );
            // SAFETY: `dc` holds 8 `f64`s.
            unsafe {
                let q = dc.as_mut_ptr();
                vst1q_f64(q, y0);
                vst1q_f64(q.add(2), y1);
            }

            let (y2, y3) = exp_core_x2(
                x2, x3, k_hl, k_lo_c1, c35, c79, cbd, c2, c4, c6, c8, ca, cc, bias,
            );
            // SAFETY: `dc` holds 8 `f64`s.
            unsafe {
                let q = dc.as_mut_ptr();
                vst1q_f64(q.add(4), y2);
                vst1q_f64(q.add(6), y3);
            }

            idx += 1;
        }

        if idx < n8 {
            exp_edge_slice_f64(&src8[idx], &mut dst8[idx]);
            idx += 1;
        }
    }

    if !src_rem.is_empty() {
        exp_edge_slice_f64(src_rem, dst_rem);
    }
}

// ============================================================================
// ln_f64: 4-element (2 x f64x2) zero-spill loop + 5-insn frexp_sqrt2
// ============================================================================

#[inline(always)]
fn frexp_sqrt2_5insn(
    x: float64x2_t,
    m_base: int64x2_t,
    mant_mask: int64x2_t,
) -> (float64x2_t, float64x2_t) {
    // SAFETY: NEON is mandatory on AArch64.
    unsafe {
        let u = vsubq_s64(vreinterpretq_s64_f64(x), m_base);
        let ef = vcvtq_f64_s64(vshrq_n_s64::<52>(u));
        let m = vreinterpretq_f64_s64(vaddq_s64(vandq_s64(u, mant_mask), m_base));

        (ef, m)
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn ln_core_x2(
    x0: float64x2_t,
    x1: float64x2_t,
    m_base: int64x2_t,
    mant_mask: int64x2_t,
    c13: float64x2_t,
    c57: float64x2_t,
    c9_lo: float64x2_t,
    c0: float64x2_t,
    c2: float64x2_t,
    c4: float64x2_t,
    c6: float64x2_t,
    c8: float64x2_t,
    ln2_hi: float64x2_t,
) -> (float64x2_t, float64x2_t) {
    // SAFETY: NEON is mandatory on AArch64.
    unsafe {
        let one = vdupq_n_f64(1.0);
        let two = vdupq_n_f64(2.0);
        let half = vdupq_n_f64(0.5);

        let (ef0, m0) = frexp_sqrt2_5insn(x0, m_base, mant_mask);
        let (ef1, m1) = frexp_sqrt2_5insn(x1, m_base, mant_mask);

        let f0 = vsubq_f64(m0, one);
        let f1 = vsubq_f64(m1, one);
        let s0 = vdivq_f64(f0, vaddq_f64(two, f0));
        let s1 = vdivq_f64(f1, vaddq_f64(two, f1));

        let z0 = vmulq_f64(s0, s0);
        let z1 = vmulq_f64(s1, s1);
        let z2_0 = vmulq_f64(z0, z0);
        let z2_1 = vmulq_f64(z1, z1);
        let z4_0 = vmulq_f64(z2_0, z2_0);
        let z4_1 = vmulq_f64(z2_1, z2_1);

        let p01_0 = vfmaq_laneq_f64::<0>(c0, z0, c13);
        let p01_1 = vfmaq_laneq_f64::<0>(c0, z1, c13);
        let p23_0 = vfmaq_laneq_f64::<1>(c2, z0, c13);
        let p23_1 = vfmaq_laneq_f64::<1>(c2, z1, c13);
        let q0_0 = vfmaq_f64(p01_0, z2_0, p23_0);
        let q0_1 = vfmaq_f64(p01_1, z2_1, p23_1);

        let p45_0 = vfmaq_laneq_f64::<0>(c4, z0, c57);
        let p45_1 = vfmaq_laneq_f64::<0>(c4, z1, c57);
        let p67_0 = vfmaq_laneq_f64::<1>(c6, z0, c57);
        let p67_1 = vfmaq_laneq_f64::<1>(c6, z1, c57);
        let q1_0 = vfmaq_f64(p45_0, z2_0, p67_0);
        let q1_1 = vfmaq_f64(p45_1, z2_1, p67_1);

        let p89_0 = vfmaq_laneq_f64::<0>(c8, z0, c9_lo);
        let p89_1 = vfmaq_laneq_f64::<0>(c8, z1, c9_lo);
        let acc0 = vfmaq_f64(q0_0, z4_0, vfmaq_f64(q1_0, z4_0, p89_0));
        let acc1 = vfmaq_f64(q0_1, z4_1, vfmaq_f64(q1_1, z4_1, p89_1));

        let poly0 = vmulq_f64(vaddq_f64(z0, z0), acc0);
        let poly1 = vmulq_f64(vaddq_f64(z1, z1), acc1);

        let hfsq0 = vmulq_f64(vmulq_f64(half, f0), f0);
        let hfsq1 = vmulq_f64(vmulq_f64(half, f1), f1);

        let corr0 = vfmaq_laneq_f64::<1>(vmulq_f64(s0, vaddq_f64(hfsq0, poly0)), ef0, c9_lo);
        let corr1 = vfmaq_laneq_f64::<1>(vmulq_f64(s1, vaddq_f64(hfsq1, poly1)), ef1, c9_lo);

        let y0 = vfmaq_f64(vsubq_f64(f0, vsubq_f64(hfsq0, corr0)), ef0, ln2_hi);
        let y1 = vfmaq_f64(vsubq_f64(f1, vsubq_f64(hfsq1, corr1)), ef1, ln2_hi);

        (y0, y1)
    }
}

#[cold]
#[inline(never)]
fn ln_edge_slice_f64(src: &[f64], dst: &mut [f64]) {
    for (&s, d) in src.iter().zip(dst) {
        *d = scalar::ln_edge_f64(s);
    }
}

#[inline]
pub(super) fn ln_f64(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len());

    let (src4, src_rem) = src.as_chunks::<4>();
    let (dst4, dst_rem) = dst.as_chunks_mut::<4>();
    let n4 = src4.len();
    assert_eq!(n4, dst4.len());

    let mut idx = 0;

    while idx < n4 {
        let t = black_box(&LN_CONSTS);
        let c13 = load_f64x2(&t.c13);
        let c57 = load_f64x2(&t.c57);
        let c9_lo = load_f64x2(&t.c9_lo);
        let c0 = load_f64x2(&t.c0);
        let c2 = load_f64x2(&t.c2);
        let c4 = load_f64x2(&t.c4);
        let c6 = load_f64x2(&t.c6);
        let c8 = load_f64x2(&t.c8);
        let ln2_hi = load_f64x2(&t.ln2_hi);
        let m_base = load_s64x2(&t.m_base);
        let mant_mask = load_s64x2(&t.mant_mask);

        while idx < n4 {
            let sc = &src4[idx];
            let dc = &mut dst4[idx];

            // SAFETY: `sc` holds 4 `f64`s.
            let (x0, x1) = unsafe {
                let p = sc.as_ptr();
                (vld1q_f64(p), vld1q_f64(p.add(2)))
            };

            if !all4_pos_normal(x0, x1) {
                break;
            }

            let (y0, y1) = ln_core_x2(
                x0, x1, m_base, mant_mask, c13, c57, c9_lo, c0, c2, c4, c6, c8, ln2_hi,
            );

            // SAFETY: `dc` holds 4 `f64`s.
            unsafe {
                let q = dc.as_mut_ptr();
                vst1q_f64(q, y0);
                vst1q_f64(q.add(2), y1);
            }

            idx += 1;
        }

        if idx < n4 {
            ln_edge_slice_f64(&src4[idx], &mut dst4[idx]);
            idx += 1;
        }
    }

    if !src_rem.is_empty() {
        ln_edge_slice_f64(src_rem, dst_rem);
    }
}

// ============================================================================
// sin_cos_f64: 4-element (2 x f64x2) zero-spill loop + 10-insn fcvtzs quadrant
// ============================================================================

#[inline(always)]
fn sin_cos_quadrant_fast(
    x: float64x2_t,
    k: float64x2_t,
    s: float64x2_t,
    c: float64x2_t,
    sign_mask: uint64x2_t,
) -> (float64x2_t, float64x2_t) {
    // SAFETY: NEON is mandatory on AArch64; `|k| <= 333_773` fits exactly in `i64`.
    unsafe {
        let ku = vreinterpretq_u64_s64(vcvtq_s64_f64(k));
        let b0 = vshlq_n_u64::<63>(ku);
        let swap = vreinterpretq_u64_s64(vshrq_n_s64::<63>(vreinterpretq_s64_u64(b0)));
        let sin_sign = vandq_u64(vshlq_n_u64::<62>(ku), sign_mask);
        let cos_sign = veorq_u64(sin_sign, b0);

        let sin_base = vbslq_f64(swap, c, s);
        let cos_base = vbslq_f64(swap, s, c);

        let sin_raw = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(sin_base), sin_sign));
        let cos_v = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(cos_base), cos_sign));
        let sin_v = vbslq_f64(vceqzq_f64(x), x, sin_raw);

        (sin_v, cos_v)
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn sin_cos_core_x2(
    x0: float64x2_t,
    x1: float64x2_t,
    tk1: float64x2_t,
    tk2: float64x2_t,
    s13: float64x2_t,
    s57: float64x2_t,
    c13: float64x2_t,
    c56: float64x2_t,
    s0: float64x2_t,
    s2: float64x2_t,
    s4: float64x2_t,
    s6: float64x2_t,
    c0: float64x2_t,
    c2: float64x2_t,
    c4: float64x2_t,
    sign_mask: uint64x2_t,
) -> (float64x2_t, float64x2_t, float64x2_t, float64x2_t) {
    // SAFETY: NEON is mandatory on AArch64.
    unsafe {
        let k0 = vrndnq_f64(vmulq_laneq_f64::<0>(x0, tk1));
        let k1 = vrndnq_f64(vmulq_laneq_f64::<0>(x1, tk1));

        let r0 = vfmsq_laneq_f64::<1>(
            vfmsq_laneq_f64::<0>(vfmsq_laneq_f64::<1>(x0, k0, tk1), k0, tk2),
            k0,
            tk2,
        );
        let r1 = vfmsq_laneq_f64::<1>(
            vfmsq_laneq_f64::<0>(vfmsq_laneq_f64::<1>(x1, k1, tk1), k1, tk2),
            k1,
            tk2,
        );

        let r2_0 = vmulq_f64(r0, r0);
        let r2_1 = vmulq_f64(r1, r1);
        let r4_0 = vmulq_f64(r2_0, r2_0);
        let r4_1 = vmulq_f64(r2_1, r2_1);
        let r8_0 = vmulq_f64(r4_0, r4_0);
        let r8_1 = vmulq_f64(r4_1, r4_1);

        // Sine polynomial.
        let ps01_0 = vfmaq_laneq_f64::<0>(s0, r2_0, s13);
        let ps01_1 = vfmaq_laneq_f64::<0>(s0, r2_1, s13);
        let ps23_0 = vfmaq_laneq_f64::<1>(s2, r2_0, s13);
        let ps23_1 = vfmaq_laneq_f64::<1>(s2, r2_1, s13);
        let qs_lo_0 = vfmaq_f64(ps01_0, r4_0, ps23_0);
        let qs_lo_1 = vfmaq_f64(ps01_1, r4_1, ps23_1);

        let ps45_0 = vfmaq_laneq_f64::<0>(s4, r2_0, s57);
        let ps45_1 = vfmaq_laneq_f64::<0>(s4, r2_1, s57);
        let ps67_0 = vfmaq_laneq_f64::<1>(s6, r2_0, s57);
        let ps67_1 = vfmaq_laneq_f64::<1>(s6, r2_1, s57);
        let qs_hi_0 = vfmaq_f64(ps45_0, r4_0, ps67_0);
        let qs_hi_1 = vfmaq_f64(ps45_1, r4_1, ps67_1);

        let ps_0 = vfmaq_f64(qs_lo_0, r8_0, qs_hi_0);
        let ps_1 = vfmaq_f64(qs_lo_1, r8_1, qs_hi_1);
        let sv_0 = vfmaq_f64(r0, vmulq_f64(r0, r2_0), ps_0);
        let sv_1 = vfmaq_f64(r1, vmulq_f64(r1, r2_1), ps_1);

        // Cosine polynomial.
        let pc01_0 = vfmaq_laneq_f64::<0>(c0, r2_0, c13);
        let pc01_1 = vfmaq_laneq_f64::<0>(c0, r2_1, c13);
        let pc23_0 = vfmaq_laneq_f64::<1>(c2, r2_0, c13);
        let pc23_1 = vfmaq_laneq_f64::<1>(c2, r2_1, c13);
        let qc_lo_0 = vfmaq_f64(pc01_0, r4_0, pc23_0);
        let qc_lo_1 = vfmaq_f64(pc01_1, r4_1, pc23_1);

        let pc45_0 = vfmaq_laneq_f64::<0>(c4, r2_0, c56);
        let pc45_1 = vfmaq_laneq_f64::<0>(c4, r2_1, c56);
        let qc_hi_0 = vfmaq_laneq_f64::<1>(pc45_0, r4_0, c56);
        let qc_hi_1 = vfmaq_laneq_f64::<1>(pc45_1, r4_1, c56);

        let pc_0 = vfmaq_f64(qc_lo_0, r8_0, qc_hi_0);
        let pc_1 = vfmaq_f64(qc_lo_1, r8_1, qc_hi_1);
        let one = vdupq_n_f64(1.0);
        let neg_half = vdupq_n_f64(-0.5);
        let cv_0 = vfmaq_f64(vfmaq_f64(one, r2_0, neg_half), r4_0, pc_0);
        let cv_1 = vfmaq_f64(vfmaq_f64(one, r2_1, neg_half), r4_1, pc_1);

        let (rs0, rc0) = sin_cos_quadrant_fast(x0, k0, sv_0, cv_0, sign_mask);
        let (rs1, rc1) = sin_cos_quadrant_fast(x1, k1, sv_1, cv_1, sign_mask);

        (rs0, rs1, rc0, rc1)
    }
}

#[cold]
#[inline(never)]
fn sin_cos_edge_slice_f64(src: &[f64], sin_dst: &mut [f64], cos_dst: &mut [f64]) {
    for ((&s, sd), cd) in src.iter().zip(sin_dst).zip(cos_dst) {
        let (sv, cv) = scalar::sin_cos_edge_f64(s);
        *sd = sv;
        *cd = cv;
    }
}

#[inline]
pub(super) fn sin_cos_f64(src: &[f64], sin_dst: &mut [f64], cos_dst: &mut [f64]) {
    assert_eq!(src.len(), sin_dst.len());
    assert_eq!(src.len(), cos_dst.len());

    let (src4, src_rem) = src.as_chunks::<4>();
    let (sin4, sin_rem) = sin_dst.as_chunks_mut::<4>();
    let (cos4, cos_rem) = cos_dst.as_chunks_mut::<4>();
    let n4 = src4.len();
    assert_eq!(n4, sin4.len());
    assert_eq!(n4, cos4.len());

    let mut idx = 0;

    while idx < n4 {
        let t = black_box(&SINCOS_CONSTS);
        let tk1 = load_f64x2(&t.tk1);
        let tk2 = load_f64x2(&t.tk2);
        let s13 = load_f64x2(&t.s13);
        let s57 = load_f64x2(&t.s57);
        let c13 = load_f64x2(&t.c13);
        let c56 = load_f64x2(&t.c56);
        let s0 = load_f64x2(&t.s0);
        let s2 = load_f64x2(&t.s2);
        let s4 = load_f64x2(&t.s4);
        let s6 = load_f64x2(&t.s6);
        let c0 = load_f64x2(&t.c0);
        let c2 = load_f64x2(&t.c2);
        let c4 = load_f64x2(&t.c4);
        let sign_mask = load_u64x2(&t.sign_mask);

        while idx < n4 {
            let sc = &src4[idx];
            let sdc = &mut sin4[idx];
            let cdc = &mut cos4[idx];

            // SAFETY: `sc` holds 4 `f64`s.
            let (x0, x1) = unsafe {
                let p = sc.as_ptr();
                (vld1q_f64(p), vld1q_f64(p.add(2)))
            };

            if !all4_abs_lt_hi32(x0, x1, TRIG_LIMIT_HI32) {
                break;
            }

            let (sv0, sv1, cv0, cv1) = sin_cos_core_x2(
                x0, x1, tk1, tk2, s13, s57, c13, c56, s0, s2, s4, s6, c0, c2, c4, sign_mask,
            );

            // SAFETY: `sdc` and `cdc` each hold 4 `f64`s.
            unsafe {
                let sq = sdc.as_mut_ptr();
                let cq = cdc.as_mut_ptr();
                vst1q_f64(sq, sv0);
                vst1q_f64(sq.add(2), sv1);
                vst1q_f64(cq, cv0);
                vst1q_f64(cq.add(2), cv1);
            }

            idx += 1;
        }

        if idx < n4 {
            sin_cos_edge_slice_f64(&src4[idx], &mut sin4[idx], &mut cos4[idx]);
            idx += 1;
        }
    }

    if !src_rem.is_empty() {
        sin_cos_edge_slice_f64(src_rem, sin_rem, cos_rem);
    }
}

// ============================================================================
// tanh_f64: 1024-elem L1 tile + 4-elem zero-spill loop + batched 2-pair patch
// ============================================================================

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn tanh_med_x2(
    x0: float64x2_t,
    x1: float64x2_t,
    ax0: float64x2_t,
    ax1: float64x2_t,
    k_hl: float64x2_t,
    k_lo_c1: float64x2_t,
    c35: float64x2_t,
    c79: float64x2_t,
    cbd: float64x2_t,
    c2: float64x2_t,
    c4: float64x2_t,
    c6: float64x2_t,
    c8: float64x2_t,
    ca: float64x2_t,
    cc: float64x2_t,
    bias: float64x2_t,
    sign_mask: uint64x2_t,
) -> (float64x2_t, float64x2_t) {
    // SAFETY: NEON is mandatory on AArch64.
    unsafe {
        let one = vdupq_n_f64(1.0);
        let two = vdupq_n_f64(2.0);

        let (e0, e1) = exp_core_x2(
            vaddq_f64(ax0, ax0),
            vaddq_f64(ax1, ax1),
            k_hl,
            k_lo_c1,
            c35,
            c79,
            cbd,
            c2,
            c4,
            c6,
            c8,
            ca,
            cc,
            bias,
        );

        let m0 = vsubq_f64(one, vdivq_f64(two, vaddq_f64(e0, one)));
        let m1 = vsubq_f64(one, vdivq_f64(two, vaddq_f64(e1, one)));

        (vbslq_f64(sign_mask, x0, m0), vbslq_f64(sign_mask, x1, m1))
    }
}

#[inline(always)]
fn tanh_small_x1(x: float64x2_t, sign_mask: uint64x2_t) -> float64x2_t {
    // SAFETY: NEON is mandatory on AArch64.
    unsafe {
        let one = vdupq_n_f64(1.0);
        let ax = vabsq_f64(x);
        let z = vmulq_f64(ax, ax);

        let p = vfmaq_f64(
            vdupq_n_f64(-0.000_293_040_293_040_293_04),
            z,
            vdupq_n_f64(-4.933_338_266_671_6e-7),
        );
        let p = vfmaq_f64(vdupq_n_f64(-0.022_222_222_222_222_223), z, p);
        let p = vfmaq_f64(vdupq_n_f64(-1.0 / 3.0), z, p);

        let q = vfmaq_f64(
            vdupq_n_f64(0.000_310_800_310_800_310_8),
            z,
            vdupq_n_f64(4.933_338_266_671_6e-7),
        );
        let q = vfmaq_f64(vdupq_n_f64(0.025_641_025_641_025_64), z, q);
        let q = vfmaq_f64(vdupq_n_f64(0.466_666_666_666_666_7), z, q);
        let q = vfmaq_f64(one, z, q);

        let m = vfmaq_f64(ax, vmulq_f64(ax, z), vdivq_f64(p, q));

        vbslq_f64(sign_mask, x, m)
    }
}

#[cold]
#[inline(never)]
fn tanh_edge_slice_f64(src: &[f64], dst: &mut [f64]) {
    for (&s, d) in src.iter().zip(dst) {
        *d = scalar::tanh_edge_f64(s);
    }
}

#[cold]
#[inline(never)]
fn tanh_small_chunk8_f64(sc: &[f64; 8], dc: &mut [f64; 8]) {
    // SAFETY: NEON is mandatory on AArch64 and `sc`/`dc` hold 8 `f64`s.
    unsafe {
        let sign_mask = vdupq_n_u64(1_u64 << 63);
        let p = sc.as_ptr();
        let q = dc.as_mut_ptr();

        vst1q_f64(q, tanh_small_x1(vld1q_f64(p), sign_mask));
        vst1q_f64(q.add(2), tanh_small_x1(vld1q_f64(p.add(2)), sign_mask));
        vst1q_f64(q.add(4), tanh_small_x1(vld1q_f64(p.add(4)), sign_mask));
        vst1q_f64(q.add(6), tanh_small_x1(vld1q_f64(p.add(6)), sign_mask));
    }
}

/// Vectorized branchless patch across up to 8 64-pair words (`<= 1024` `f64`s).
/// Loads Padé constants once per 1024-element tile and pipelines 2 `fdiv.2d`s per step.
#[inline(never)]
fn tanh_patch_small_words(src2: &[[f64; 2]], dst2: &mut [[f64; 2]], masks: &[u64; 8]) {
    // SAFETY: NEON is mandatory on AArch64.
    unsafe {
        let one = vdupq_n_f64(1.0);
        let small_b = vdupq_n_f64(0.6);
        let sign_mask = vdupq_n_u64(1_u64 << 63);
        let p3 = vdupq_n_f64(-4.933_338_266_671_6e-7);
        let p2 = vdupq_n_f64(-0.000_293_040_293_040_293_04);
        let p1 = vdupq_n_f64(-0.022_222_222_222_222_223);
        let p0 = vdupq_n_f64(-1.0 / 3.0);
        let q4 = vdupq_n_f64(4.933_338_266_671_6e-7);
        let q3 = vdupq_n_f64(0.000_310_800_310_800_310_8);
        let q2 = vdupq_n_f64(0.025_641_025_641_025_64);
        let q1 = vdupq_n_f64(0.466_666_666_666_666_7);

        for (w, &raw_mask) in masks.iter().enumerate() {
            let mut pair_mask = raw_mask;
            let word_base = w * 64;

            while pair_mask != 0 {
                let v0 = word_base + pair_mask.trailing_zeros() as usize;
                pair_mask &= pair_mask - 1;

                if pair_mask != 0 {
                    let v1 = word_base + pair_mask.trailing_zeros() as usize;
                    pair_mask &= pair_mask - 1;

                    let x0 = vld1q_f64(src2[v0].as_ptr());
                    let x1 = vld1q_f64(src2[v1].as_ptr());
                    let old0 = vld1q_f64(dst2[v0].as_ptr());
                    let old1 = vld1q_f64(dst2[v1].as_ptr());

                    let ax0 = vabsq_f64(x0);
                    let ax1 = vabsq_f64(x1);
                    let is_s0 = vcleq_f64(ax0, small_b);
                    let is_s1 = vcleq_f64(ax1, small_b);

                    let z0 = vmulq_f64(ax0, ax0);
                    let z1 = vmulq_f64(ax1, ax1);

                    let pn0 = vfmaq_f64(p0, z0, vfmaq_f64(p1, z0, vfmaq_f64(p2, z0, p3)));
                    let pn1 = vfmaq_f64(p0, z1, vfmaq_f64(p1, z1, vfmaq_f64(p2, z1, p3)));

                    let qd0 = vfmaq_f64(
                        one,
                        z0,
                        vfmaq_f64(q1, z0, vfmaq_f64(q2, z0, vfmaq_f64(q3, z0, q4))),
                    );
                    let qd1 = vfmaq_f64(
                        one,
                        z1,
                        vfmaq_f64(q1, z1, vfmaq_f64(q2, z1, vfmaq_f64(q3, z1, q4))),
                    );

                    let m0 = vfmaq_f64(ax0, vmulq_f64(ax0, z0), vdivq_f64(pn0, qd0));
                    let m1 = vfmaq_f64(ax1, vmulq_f64(ax1, z1), vdivq_f64(pn1, qd1));

                    let y0 = vbslq_f64(is_s0, vbslq_f64(sign_mask, x0, m0), old0);
                    let y1 = vbslq_f64(is_s1, vbslq_f64(sign_mask, x1, m1), old1);

                    vst1q_f64(dst2[v0].as_mut_ptr(), y0);
                    vst1q_f64(dst2[v1].as_mut_ptr(), y1);
                } else {
                    let x0 = vld1q_f64(src2[v0].as_ptr());
                    let old0 = vld1q_f64(dst2[v0].as_ptr());
                    let ax0 = vabsq_f64(x0);
                    let is_s0 = vcleq_f64(ax0, small_b);
                    let z0 = vmulq_f64(ax0, ax0);

                    let pn0 = vfmaq_f64(p0, z0, vfmaq_f64(p1, z0, vfmaq_f64(p2, z0, p3)));
                    let qd0 = vfmaq_f64(
                        one,
                        z0,
                        vfmaq_f64(q1, z0, vfmaq_f64(q2, z0, vfmaq_f64(q3, z0, q4))),
                    );
                    let m0 = vfmaq_f64(ax0, vmulq_f64(ax0, z0), vdivq_f64(pn0, qd0));
                    let y0 = vbslq_f64(is_s0, vbslq_f64(sign_mask, x0, m0), old0);

                    vst1q_f64(dst2[v0].as_mut_ptr(), y0);
                }
            }
        }
    }
}

/// Process an L1-resident tile of up to 128 8-element chunks (`<= 1024` `f64`s =
/// `8 KB` src + `8 KB` dst). Loads `EXP_CONSTS` once per 1024-element tile and
/// accumulates each 16-chunk `u64` small-pair bitmask purely in a GPR register.
#[inline(never)]
fn tanh_tile_1024_f64(src_tile: &[[f64; 8]], dst_tile: &mut [[f64; 8]]) {
    const MED_SPAN: u32 = TANH_SAT_HI32 - TANH_SMALL_HI32;
    const BIT_WEIGHTS: [u32; 4] = [1, 2, 4, 8];

    let tile_len = src_tile.len();
    assert_eq!(tile_len, dst_tile.len());

    let mut masks = [0_u64; 8];
    let mut any_small = 0_u64;
    let mut idx = 0;

    while idx < tile_len {
        let mut hit_all_small = false;

        // Load constants once per 1024-element tile (only reloaded after a cold break).
        let t = black_box(&EXP_CONSTS);
        let k_hl = load_f64x2(&t.k_hl);
        let k_lo_c1 = load_f64x2(&t.k_lo_c1);
        let c35 = load_f64x2(&t.c35);
        let c79 = load_f64x2(&t.c79);
        let cbd = load_f64x2(&t.cbd);
        let c2 = load_f64x2(&t.c2);
        let c4 = load_f64x2(&t.c4);
        let c6 = load_f64x2(&t.c6);
        let c8 = load_f64x2(&t.c8);
        let ca = load_f64x2(&t.ca);
        let cc = load_f64x2(&t.cc);
        let bias = load_f64x2(&t.bias);
        // SAFETY: NEON is mandatory on AArch64.
        let (sign_mask, small_hi32_v, bit_w) = unsafe {
            (
                vdupq_n_u64(1_u64 << 63),
                vdupq_n_u32(TANH_SMALL_HI32),
                vld1q_u32(BIT_WEIGHTS.as_ptr()),
            )
        };

        'tile_fast: while idx < tile_len {
            let w = idx >> 4;
            let word_end = ((w + 1) << 4).min(tile_len);
            let mut word_mask = masks[w];

            while idx < word_end {
                let sc = &src_tile[idx];
                let dc = &mut dst_tile[idx];

                // SAFETY: `sc` holds 8 `f64`s.
                let (x0, x1, ax0, ax1, mx, bits4) = unsafe {
                    let p = sc.as_ptr();
                    let x0 = vld1q_f64(p);
                    let x1 = vld1q_f64(p.add(2));
                    let x2 = vld1q_f64(p.add(4));
                    let x3 = vld1q_f64(p.add(6));

                    let ax0 = vabsq_f64(x0);
                    let ax1 = vabsq_f64(x1);
                    let ax2 = vabsq_f64(x2);
                    let ax3 = vabsq_f64(x3);

                    let h01 = hi32_pair(ax0, ax1);
                    let h23 = hi32_pair(ax2, ax3);
                    let mx = vmaxvq_u32(vmaxq_u32(h01, h23));
                    let pair_min = vpminq_u32(h01, h23);
                    let bits4 = vaddvq_u32(vandq_u32(vcleq_u32(pair_min, small_hi32_v), bit_w));

                    (x0, x1, ax0, ax1, mx, bits4)
                };

                if mx.wrapping_sub(TANH_SMALL_HI32) >= MED_SPAN {
                    masks[w] = word_mask;
                    any_small |= word_mask;
                    hit_all_small = mx < TANH_SMALL_HI32;
                    break 'tile_fast;
                }

                word_mask |= u64::from(bits4) << ((idx & 15) * 4);

                let (y0, y1) = tanh_med_x2(
                    x0, x1, ax0, ax1, k_hl, k_lo_c1, c35, c79, cbd, c2, c4, c6, c8, ca, cc, bias,
                    sign_mask,
                );
                // SAFETY: `sc` and `dc` each hold 8 `f64`s.
                let (x2, x3, ax2, ax3) = unsafe {
                    let q = dc.as_mut_ptr();
                    vst1q_f64(q, y0);
                    vst1q_f64(q.add(2), y1);

                    let p = sc.as_ptr();
                    let x2 = vld1q_f64(p.add(4));
                    let x3 = vld1q_f64(p.add(6));
                    (x2, x3, vabsq_f64(x2), vabsq_f64(x3))
                };

                let (y2, y3) = tanh_med_x2(
                    x2, x3, ax2, ax3, k_hl, k_lo_c1, c35, c79, cbd, c2, c4, c6, c8, ca, cc, bias,
                    sign_mask,
                );
                // SAFETY: `dc` holds 8 `f64`s.
                unsafe {
                    let q = dc.as_mut_ptr();
                    vst1q_f64(q.add(4), y2);
                    vst1q_f64(q.add(6), y3);
                }

                idx += 1;
            }

            masks[w] = word_mask;
            any_small |= word_mask;
        }

        if idx < tile_len {
            if hit_all_small {
                tanh_small_chunk8_f64(&src_tile[idx], &mut dst_tile[idx]);
            } else {
                tanh_edge_slice_f64(&src_tile[idx], &mut dst_tile[idx]);
            }

            idx += 1;
        }
    }

    if any_small != 0 {
        let (src2, _) = src_tile.as_flattened().as_chunks::<2>();
        let (dst2, _) = dst_tile.as_flattened_mut().as_chunks_mut::<2>();
        tanh_patch_small_words(src2, dst2, &masks);
    }
}

#[inline]
pub(super) fn tanh_f64(src: &[f64], dst: &mut [f64]) {
    const TILE_CHUNKS: usize = 128; // 128 * 8 = 1024 f64s = 8 KB src + 8 KB dst (L1-resident)

    assert_eq!(src.len(), dst.len());

    let (src8, src_rem) = src.as_chunks::<8>();
    let (dst8, dst_rem) = dst.as_chunks_mut::<8>();
    let n8 = src8.len();
    assert_eq!(n8, dst8.len());

    let mut base = 0;

    while base < n8 {
        let tile_len = (n8 - base).min(TILE_CHUNKS);
        tanh_tile_1024_f64(
            &src8[base..base + tile_len],
            &mut dst8[base..base + tile_len],
        );
        base += tile_len;
    }

    if !src_rem.is_empty() {
        tanh_edge_slice_f64(src_rem, dst_rem);
    }
}

/// Fast 5-instruction `frexp_sqrt2` helper for `NeonF64` (used by `ln_1p_f64` and `softplus_f64`).
#[inline(always)]
pub(super) fn frexp_sqrt2_neon(x: float64x2_t) -> (float64x2_t, float64x2_t) {
    // SAFETY: NEON is mandatory on AArch64.
    unsafe {
        frexp_sqrt2_5insn(
            x,
            vdupq_n_s64(FREXP_M_BASE_S64),
            vdupq_n_s64(FREXP_MANT_MASK_S64),
        )
    }
}

/// Fast `fcvtzs` quadrant reconstruction helper for `NeonF64`.
#[inline(always)]
pub(super) fn sin_cos_quadrant_neon(
    k: float64x2_t,
    s: float64x2_t,
    c: float64x2_t,
) -> (float64x2_t, float64x2_t) {
    // SAFETY: NEON is mandatory on AArch64.
    unsafe {
        let sign_mask = vdupq_n_u64(1_u64 << 63);
        let ku = vreinterpretq_u64_s64(vcvtq_s64_f64(k));
        let b0 = vshlq_n_u64::<63>(ku);
        let swap = vreinterpretq_u64_s64(vshrq_n_s64::<63>(vreinterpretq_s64_u64(b0)));
        let sin_sign = vandq_u64(vshlq_n_u64::<62>(ku), sign_mask);
        let cos_sign = veorq_u64(sin_sign, b0);

        let sin_base = vbslq_f64(swap, c, s);
        let cos_base = vbslq_f64(swap, s, c);

        (
            vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(sin_base), sin_sign)),
            vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(cos_base), cos_sign)),
        )
    }
}

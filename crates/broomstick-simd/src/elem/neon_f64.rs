//! Hand-tuned `aarch64` ARM NEON `f64` elementary kernels (`exp`, `ln`,
//! `sin_cos`, `tanh`) preserving 100% bit-for-bit cross-ISA parity with
//! [`broomstick_core::math`].
//!
//! Key microarchitectural techniques for Apple Silicon / AArch64 NEON:
//! - Pack **multiplier** constants (`c1, c3, c5, ...`) in pairs into `float64x2_t`
//!   registers accessed exclusively via indexed `fmla.2d Vd, Vn, Vm.d[lane]` /
//!   `fmls.2d` (`vfmaq_laneq_f64` / `vfmsq_laneq_f64`) without `vdupq_laneq_f64`,
//!   so LLVM LICM never re-expands packed pairs into duplicate splat registers.
//! - Load **all** vector constants (including `1.0` and `0.5` accumulator seeds)
//!   through an opaque `black_box(&TABLE)` reference **inside** each outer loop
//!   immediately before the call-free inner loop, preventing both LICM hoisting
//!   across cold `bl` edge handlers and `fmov.2d #imm` rematerialization inside
//!   the hot loop (turning rematerialized immediates into zero-cycle `mov.16b`).
//! - Process `8` `f64`s (`2 × 2 f64x2`) per inner-loop iteration in `exp_f64`,
//!   `ln_f64`, `sin_cos_f64`, and `tanh_f64`, using zero-instruction `asm!`
//!   scheduling fences between halves so live registers stay cleanly below 32
//!   with zero stack spills.
//! - 5-instruction bit-exact integer-carry `frexp_sqrt2` (zero comparisons,
//!   zero selects, only 2 constants) and exact power-of-2 polynomial scaling in
//!   `ln_f64` and `tanh_f64`.
//! - 8-element `hi32` range checks via `uzp2.4s` + `umaxv.4s` (excluding `±0.0`
//!   in `sin_cos_f64` so quadrant reconstruction uses 3-instruction `bit`/`bif`).
//! - 1024-element L1-tiled call-free power-of-2 fused `exp(2|x|)` + element-level
//!   `u16x8` flag stream compressed via NEON `uzp1.16b` + `addp.16b` and unpacked
//!   branchlessly in parallel `(lo32, hi32)` GPR bursts for the `|x| <= 0.6` Padé
//!   patch in `tanh_f64`.
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::aarch64::*;
use core::arch::asm;
use core::hint::black_box;
use core::mem::MaybeUninit;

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

/// Constant table for `exp_f64` (`13` 128-bit registers total).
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
    half: [f64; 2],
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
    half: [0.5; 2],
};

/// Constant table for `tanh_f64` medium path (`16` 128-bit registers total).
///
/// Absorbs the `2 * |x|` scaling into exact power-of-2 scaled constants (`c_i * 2^(i+1)`)
/// so `exp(2|x|)` evaluates directly on `|x|` without `2*|x|`, `p01'` starts from opaque
/// `one`, and `0.5 * (e + 1)` fuses into a single bit-exact `fma(half, poly', 2^k)` using
/// zero-cycle `mov.16b` renames instead of rematerialized `fmov.2d #imm` instructions.
#[repr(align(64))]
struct TanhExpConsts {
    k_hl: [f64; 2],    // [2 * LOG2_E, 0.5 * LN2_HI]
    k_lo_c1: [f64; 2], // [0.5 * LN2_LO, 4 * (1/6)]
    c35: [f64; 2],     // [16 * (1/120), 64 * (1/5040)]
    c79: [f64; 2],     // [256 * (1/362880), 1024 * (1/39916800)]
    cbd: [f64; 2],     // [4096 * (1/6227020800), 16384 * (1/1307674368000)]
    c2: [f64; 2],
    c4: [f64; 2],
    c6: [f64; 2],
    c8: [f64; 2],
    ca: [f64; 2],
    cc: [f64; 2],
    bias: [f64; 2],
    one: [f64; 2],
    half: [f64; 2],
    sign_mask: [u64; 2],
    small_hi32: [u32; 4],
}

static TANH_EXP_CONSTS: TanhExpConsts = TanhExpConsts {
    k_hl: [2.0 * LOG2_E_F64, 0.5 * LN2_HI_F64],
    k_lo_c1: [0.5 * LN2_LO_F64, 4.0 * (1.0 / 6.0)],
    c35: [16.0 * (1.0 / 120.0), 64.0 * (1.0 / 5_040.0)],
    c79: [256.0 * (1.0 / 362_880.0), 1_024.0 * (1.0 / 39_916_800.0)],
    cbd: [
        4_096.0 * (1.0 / 6_227_020_800.0),
        16_384.0 * (1.0 / 1_307_674_368_000.0),
    ],
    c2: [8.0 * (1.0 / 24.0); 2],
    c4: [32.0 * (1.0 / 720.0); 2],
    c6: [128.0 * (1.0 / 40_320.0); 2],
    c8: [512.0 * (1.0 / 3_628_800.0); 2],
    ca: [2_048.0 * (1.0 / 479_001_600.0); 2],
    cc: [8_192.0 * (1.0 / 87_178_291_200.0); 2],
    bias: [EXP2_BIAS_F64; 2],
    one: [1.0; 2],
    half: [0.5; 2],
    sign_mask: [1_u64 << 63; 2],
    small_hi32: [TANH_SMALL_HI32; 4],
};

/// Constant table for `ln_f64` (`11` 128-bit registers total).
///
/// Polynomial coefficients are scaled by exact power-of-2 factor `2.0` (`2/(2k+1)`),
/// eliminating `vaddq_f64(z, z)` while producing bit-identical `2*z*acc == z*(2*acc)`.
#[repr(align(64))]
struct LnConsts {
    c13: [f64; 2],   // [2/5, 2/9]
    c57: [f64; 2],   // [2/13, 2/17]
    c9_lo: [f64; 2], // [2/21, LN2_LO]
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
    c13: [2.0 * (1.0 / 5.0), 2.0 * (1.0 / 9.0)],
    c57: [2.0 * (1.0 / 13.0), 2.0 * (1.0 / 17.0)],
    c9_lo: [2.0 * (1.0 / 21.0), LN2_LO_F64],
    c0: [2.0 * (1.0 / 3.0); 2],
    c2: [2.0 * (1.0 / 7.0); 2],
    c4: [2.0 * (1.0 / 11.0); 2],
    c6: [2.0 * (1.0 / 15.0); 2],
    c8: [2.0 * (1.0 / 19.0); 2],
    ln2_hi: [LN2_HI_F64; 2],
    m_base: [FREXP_M_BASE_S64; 2],
    mant_mask: [FREXP_MANT_MASK_S64; 2],
};

/// Constant table for `sin_cos_f64` (`15` 128-bit registers total).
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
    one: [f64; 2],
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
    one: [1.0; 2],
    sign_mask: [1_u64 << 63; 2],
};

/// Constant table for `tanh_f64` small-magnitude Padé patch (`10` 128-bit registers).
#[repr(align(64))]
struct TanhPadeConsts {
    small_b: [f64; 2],
    p3: [f64; 2],
    p2: [f64; 2],
    p1: [f64; 2],
    p0: [f64; 2],
    q4: [f64; 2],
    q3: [f64; 2],
    q2: [f64; 2],
    q1: [f64; 2],
    one: [f64; 2],
}

static TANH_PADE_CONSTS: TanhPadeConsts = TanhPadeConsts {
    small_b: [0.6; 2],
    p3: [-4.933_338_266_671_6e-7; 2],
    p2: [-0.000_293_040_293_040_293_04; 2],
    p1: [-0.022_222_222_222_222_223; 2],
    p0: [-1.0 / 3.0; 2],
    q4: [4.933_338_266_671_6e-7; 2],
    q3: [0.000_310_800_310_800_310_8; 2],
    q2: [0.025_641_025_641_025_64; 2],
    q1: [0.466_666_666_666_666_7; 2],
    one: [1.0; 2],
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

#[inline(always)]
fn load_u32x4(p: &[u32; 4]) -> uint32x4_t {
    // SAFETY: `p` holds 4 `u32`s.
    unsafe { vld1q_u32(p.as_ptr()) }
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

/// Returns `true` iff all 4 `f64`s in `[x0, x1]` satisfy `0 < hi32(|x|) < TRIG_LIMIT_HI32`.
#[inline(always)]
fn all4_trig_nonzero(x0: float64x2_t, x1: float64x2_t) -> bool {
    // SAFETY: NEON is mandatory on AArch64.
    unsafe {
        let sign32 = vdupq_n_u32(0x8000_0000);
        let one32 = vdupq_n_u32(1);
        let h01 = vsubq_u32(vbicq_u32(hi32_pair(x0, x1), sign32), one32);

        vmaxvq_u32(h01) < (TRIG_LIMIT_HI32 - 1)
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

/// Returns `true` iff all 8 `f64`s in `[x0, x1, x2, x3]` satisfy `0 < hi32(|x|) < TRIG_LIMIT_HI32`.
///
/// Excludes `±0.0` (and extreme subnormals with `hi32 == 0`), `|x| >= 524_288`, `±∞`, and `NaN`,
/// so the fast path does not need to keep `x` live across polynomials to preserve `sin(-0.0) = -0.0`.
#[inline(always)]
fn all8_trig_nonzero(x0: float64x2_t, x1: float64x2_t, x2: float64x2_t, x3: float64x2_t) -> bool {
    // SAFETY: NEON is mandatory on AArch64.
    unsafe {
        let sign32 = vdupq_n_u32(0x8000_0000);
        let one32 = vdupq_n_u32(1);
        let h01 = vsubq_u32(vbicq_u32(hi32_pair(x0, x1), sign32), one32);
        let h23 = vsubq_u32(vbicq_u32(hi32_pair(x2, x3), sign32), one32);
        let mx = vmaxq_u32(h01, h23);

        vmaxvq_u32(mx) < (TRIG_LIMIT_HI32 - 1)
    }
}

/// Returns `true` iff all 8 `f64`s in `[x0, x1, x2, x3]` lie in `[MIN_POSITIVE, MAX]`.
#[inline(always)]
fn all8_pos_normal(x0: float64x2_t, x1: float64x2_t, x2: float64x2_t, x3: float64x2_t) -> bool {
    // SAFETY: NEON is mandatory on AArch64.
    unsafe {
        let min_pos = vdupq_n_u32(LN_MIN_POS_HI32);
        let h01 = vsubq_u32(hi32_pair(x0, x1), min_pos);
        let h23 = vsubq_u32(hi32_pair(x2, x3), min_pos);
        let mx = vmaxq_u32(h01, h23);

        vmaxvq_u32(mx) < LN_SPAN_HI32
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
    half: float64x2_t,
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
        let half = load_f64x2(&t.half);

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
                x0, x1, k_hl, k_lo_c1, c35, c79, cbd, c2, c4, c6, c8, ca, cc, bias, half,
            );
            // SAFETY: `dc` holds 8 `f64`s.
            unsafe {
                let q = dc.as_mut_ptr();
                vst1q_f64(q, y0);
                vst1q_f64(q.add(2), y1);
            }

            let (y2, y3) = exp_core_x2(
                x2, x3, k_hl, k_lo_c1, c35, c79, cbd, c2, c4, c6, c8, ca, cc, bias, half,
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
        exp_tail_f64(src_rem, dst_rem);
    }
}

/// Vectorized 4-wide (`2 × float64x2_t`) and 2-wide (`float64x2_t`) tail path for `exp_f64`
/// so 4-wide SoA batches (`len == 4`) and trailing remainders run in NEON rather than scalar.
#[inline]
fn exp_tail_f64(mut src: &[f64], mut dst: &mut [f64]) {
    if src.len() >= 2 {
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
        let half = load_f64x2(&t.half);

        if src.len() >= 4 {
            // SAFETY: `src.len() >= 4` and `dst.len() == src.len()`.
            let (x0, x1) = unsafe { (vld1q_f64(src.as_ptr()), vld1q_f64(src.as_ptr().add(2))) };

            if all4_abs_lt_hi32(x0, x1, EXP_LIMIT_HI32) {
                let (y0, y1) = exp_core_x2(
                    x0, x1, k_hl, k_lo_c1, c35, c79, cbd, c2, c4, c6, c8, ca, cc, bias, half,
                );
                // SAFETY: `dst.len() >= 4`.
                unsafe {
                    vst1q_f64(dst.as_mut_ptr(), y0);
                    vst1q_f64(dst.as_mut_ptr().add(2), y1);
                }
            } else {
                exp_edge_slice_f64(&src[..4], &mut dst[..4]);
            }

            src = &src[4..];
            dst = &mut dst[4..];
        }

        if src.len() >= 2 {
            // SAFETY: `src.len() >= 2` and `dst.len() == src.len()`.
            let x0 = unsafe { vld1q_f64(src.as_ptr()) };

            if all4_abs_lt_hi32(x0, x0, EXP_LIMIT_HI32) {
                let (y0, _) = exp_core_x2(
                    x0, x0, k_hl, k_lo_c1, c35, c79, cbd, c2, c4, c6, c8, ca, cc, bias, half,
                );
                // SAFETY: `dst.len() >= 2`.
                unsafe {
                    vst1q_f64(dst.as_mut_ptr(), y0);
                }
            } else {
                exp_edge_slice_f64(&src[..2], &mut dst[..2]);
            }

            src = &src[2..];
            dst = &mut dst[2..];
        }
    }

    if !src.is_empty() {
        exp_edge_slice_f64(src, dst);
    }
}

// ============================================================================
// ln_f64: 8-element (2 x 2 f64x2) zero-spill loop + 5-insn frexp_sqrt2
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
        let half = vdupq_n_f64(0.5);

        let (ef0, m0) = frexp_sqrt2_5insn(x0, m_base, mant_mask);
        let (ef1, m1) = frexp_sqrt2_5insn(x1, m_base, mant_mask);

        // By Sterbenz's lemma, `f = m - 1` is exact for `m ∈ [√2/2, √2] ⊂ [0.5, 2.0]`,
        // so `m + 1 == 2 + (m - 1)` bit-for-bit while running in parallel with `m - 1`.
        let f0 = vsubq_f64(m0, one);
        let d0 = vaddq_f64(m0, one);
        let f1 = vsubq_f64(m1, one);
        let d1 = vaddq_f64(m1, one);

        let s0 = vdivq_f64(f0, d0);
        let s1 = vdivq_f64(f1, d1);

        // Compute `hfsq = (0.5 * f) * f` under the `fdiv.2d` latency shadow.
        let hfsq0 = vmulq_f64(vmulq_f64(half, f0), f0);
        let hfsq1 = vmulq_f64(vmulq_f64(half, f1), f1);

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

        // Coefficients `c0..c9` are pre-scaled by exact power-of-2 factor `2.0`,
        // so `z * acc_2x == (2 * z) * acc` bit-for-bit without `vaddq_f64(z, z)`.
        let poly0 = vmulq_f64(z0, acc0);
        let poly1 = vmulq_f64(z1, acc1);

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

    let (src8, src_rem) = src.as_chunks::<8>();
    let (dst8, dst_rem) = dst.as_chunks_mut::<8>();
    let n8 = src8.len();
    assert_eq!(n8, dst8.len());

    let mut idx = 0;

    while idx < n8 {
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

            if !all8_pos_normal(x0, x1, x2, x3) {
                break;
            }

            let (y0, y1) = ln_core_x2(
                x0, x1, m_base, mant_mask, c13, c57, c9_lo, c0, c2, c4, c6, c8, ln2_hi,
            );
            // SAFETY: `dc` holds 8 `f64`s; the zero-instruction asm fence keeps the two
            // `ln_core_x2` blocks disjoint so all 11 `LN_CONSTS` stay pinned in registers.
            let (x2, x3) = unsafe {
                let q = dc.as_mut_ptr();
                vst1q_f64(q, y0);
                vst1q_f64(q.add(2), y1);

                let (mut a2, mut a3) = (x2, x3);
                asm!(
                    "/* {0:v} {1:v} {2:v} {3:v} */",
                    in(vreg) y0,
                    in(vreg) y1,
                    inout(vreg) a2,
                    inout(vreg) a3,
                    options(nomem, nostack, preserves_flags),
                );
                (a2, a3)
            };

            let (y2, y3) = ln_core_x2(
                x2, x3, m_base, mant_mask, c13, c57, c9_lo, c0, c2, c4, c6, c8, ln2_hi,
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
            ln_edge_slice_f64(&src8[idx], &mut dst8[idx]);
            idx += 1;
        }
    }

    if !src_rem.is_empty() {
        ln_tail_f64(src_rem, dst_rem);
    }
}

/// Vectorized 4-wide (`2 × float64x2_t`) and 2-wide (`float64x2_t`) tail path for `ln_f64`.
#[inline]
fn ln_tail_f64(mut src: &[f64], mut dst: &mut [f64]) {
    if src.len() >= 2 {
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

        if src.len() >= 4 {
            // SAFETY: `src.len() >= 4` and `dst.len() == src.len()`.
            let (x0, x1) = unsafe { (vld1q_f64(src.as_ptr()), vld1q_f64(src.as_ptr().add(2))) };

            if all4_pos_normal(x0, x1) {
                let (y0, y1) = ln_core_x2(
                    x0, x1, m_base, mant_mask, c13, c57, c9_lo, c0, c2, c4, c6, c8, ln2_hi,
                );
                // SAFETY: `dst.len() >= 4`.
                unsafe {
                    vst1q_f64(dst.as_mut_ptr(), y0);
                    vst1q_f64(dst.as_mut_ptr().add(2), y1);
                }
            } else {
                ln_edge_slice_f64(&src[..4], &mut dst[..4]);
            }

            src = &src[4..];
            dst = &mut dst[4..];
        }

        if src.len() >= 2 {
            // SAFETY: `src.len() >= 2` and `dst.len() == src.len()`.
            let x0 = unsafe { vld1q_f64(src.as_ptr()) };

            if all4_pos_normal(x0, x0) {
                let (y0, _) = ln_core_x2(
                    x0, x0, m_base, mant_mask, c13, c57, c9_lo, c0, c2, c4, c6, c8, ln2_hi,
                );
                // SAFETY: `dst.len() >= 2`.
                unsafe {
                    vst1q_f64(dst.as_mut_ptr(), y0);
                }
            } else {
                ln_edge_slice_f64(&src[..2], &mut dst[..2]);
            }

            src = &src[2..];
            dst = &mut dst[2..];
        }
    }

    if !src.is_empty() {
        ln_edge_slice_f64(src, dst);
    }
}

// ============================================================================
// sin_cos_f64: 8-element (2 x 2 f64x2) zero-spill loop + nonzero quadrant fast path
// ============================================================================

#[inline(always)]
fn sin_cos_quadrant_nonzero(
    k: float64x2_t,
    s: float64x2_t,
    c: float64x2_t,
    sign_mask: uint64x2_t,
) -> (float64x2_t, float64x2_t) {
    // SAFETY: NEON is mandatory on AArch64; `|k| <= 333_773` fits exactly in `i64`
    // and caller guarantees `x != 0.0`, so `sin(-0.0) = -0.0` masking is unnecessary.
    // Using `bit` + `bif` reuses `swap` read-only without emitting a redundant `cmeq`.
    unsafe {
        let ku = vreinterpretq_u64_s64(vcvtq_s64_f64(k));
        let b0 = vshlq_n_u64::<63>(ku);
        let swap = vreinterpretq_u64_s64(vshrq_n_s64::<63>(vreinterpretq_s64_u64(b0)));
        let sin_sign = vandq_u64(vshlq_n_u64::<62>(ku), sign_mask);
        let cos_sign = veorq_u64(sin_sign, b0);

        let sin_base: float64x2_t;
        let mut cos_base = s;
        asm!(
            "mov {sin_b:v}.16b, {cos_b:v}.16b",
            "bit {sin_b:v}.16b, {c:v}.16b, {sw:v}.16b",
            "bif {cos_b:v}.16b, {c:v}.16b, {sw:v}.16b",
            sin_b = out(vreg) sin_base,
            cos_b = inout(vreg) cos_base,
            c = in(vreg) c,
            sw = in(vreg) swap,
            options(pure, nomem, nostack, preserves_flags),
        );

        let sin_v = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(sin_base), sin_sign));
        let cos_v = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(cos_base), cos_sign));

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
    one: float64x2_t,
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
        let neg_half = vdupq_n_f64(-0.5);
        let cv_0 = vfmaq_f64(vfmaq_f64(one, r2_0, neg_half), r4_0, pc_0);
        let cv_1 = vfmaq_f64(vfmaq_f64(one, r2_1, neg_half), r4_1, pc_1);

        let (rs0, rc0) = sin_cos_quadrant_nonzero(k0, sv_0, cv_0, sign_mask);
        let (rs1, rc1) = sin_cos_quadrant_nonzero(k1, sv_1, cv_1, sign_mask);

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

    let (src8, src_rem) = src.as_chunks::<8>();
    let (sin8, sin_rem) = sin_dst.as_chunks_mut::<8>();
    let (cos8, cos_rem) = cos_dst.as_chunks_mut::<8>();
    let n8 = src8.len();
    assert_eq!(n8, sin8.len());
    assert_eq!(n8, cos8.len());

    let mut idx = 0;

    while idx < n8 {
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
        let one = load_f64x2(&t.one);
        let sign_mask = load_u64x2(&t.sign_mask);

        while idx < n8 {
            let sc = &src8[idx];
            let sdc = &mut sin8[idx];
            let cdc = &mut cos8[idx];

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

            if !all8_trig_nonzero(x0, x1, x2, x3) {
                break;
            }

            let (sv0, sv1, cv0, cv1) = sin_cos_core_x2(
                x0, x1, tk1, tk2, s13, s57, c13, c56, s0, s2, s4, s6, c0, c2, c4, one, sign_mask,
            );
            // SAFETY: `sdc` and `cdc` each hold 8 `f64`s; the zero-instruction asm fence
            // releases `(sv0, sv1, cv0, cv1)` temporaries before `(x2, x3)` begins so all
            // 15 `SINCOS_CONSTS` stay pinned in registers with zero stack spills.
            let (x2, x3) = unsafe {
                let sq = sdc.as_mut_ptr();
                let cq = cdc.as_mut_ptr();
                vst1q_f64(sq, sv0);
                vst1q_f64(sq.add(2), sv1);
                vst1q_f64(cq, cv0);
                vst1q_f64(cq.add(2), cv1);

                let (mut a2, mut a3) = (x2, x3);
                asm!(
                    "/* {0:v} {1:v} {2:v} {3:v} {4:v} {5:v} */",
                    in(vreg) sv0,
                    in(vreg) sv1,
                    in(vreg) cv0,
                    in(vreg) cv1,
                    inout(vreg) a2,
                    inout(vreg) a3,
                    options(nomem, nostack, preserves_flags),
                );
                (a2, a3)
            };

            let (sv2, sv3, cv2, cv3) = sin_cos_core_x2(
                x2, x3, tk1, tk2, s13, s57, c13, c56, s0, s2, s4, s6, c0, c2, c4, one, sign_mask,
            );
            // SAFETY: `sdc` and `cdc` each hold 8 `f64`s.
            unsafe {
                let sq = sdc.as_mut_ptr();
                let cq = cdc.as_mut_ptr();
                vst1q_f64(sq.add(4), sv2);
                vst1q_f64(sq.add(6), sv3);
                vst1q_f64(cq.add(4), cv2);
                vst1q_f64(cq.add(6), cv3);
            }

            idx += 1;
        }

        if idx < n8 {
            sin_cos_edge_slice_f64(&src8[idx], &mut sin8[idx], &mut cos8[idx]);
            idx += 1;
        }
    }

    if !src_rem.is_empty() {
        sin_cos_tail_f64(src_rem, sin_rem, cos_rem);
    }
}

/// Vectorized 4-wide (`2 × float64x2_t`) and 2-wide (`float64x2_t`) tail path for `sin_cos_f64`.
#[inline]
fn sin_cos_tail_f64(mut src: &[f64], mut sin_dst: &mut [f64], mut cos_dst: &mut [f64]) {
    if src.len() >= 2 {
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
        let one = load_f64x2(&t.one);
        let sign_mask = load_u64x2(&t.sign_mask);

        if src.len() >= 4 {
            // SAFETY: `src.len() >= 4` and output slices match `src.len()`.
            let (x0, x1) = unsafe { (vld1q_f64(src.as_ptr()), vld1q_f64(src.as_ptr().add(2))) };

            if all4_trig_nonzero(x0, x1) {
                let (sv0, sv1, cv0, cv1) = sin_cos_core_x2(
                    x0, x1, tk1, tk2, s13, s57, c13, c56, s0, s2, s4, s6, c0, c2, c4, one,
                    sign_mask,
                );
                // SAFETY: `sin_dst.len() >= 4` and `cos_dst.len() >= 4`.
                unsafe {
                    vst1q_f64(sin_dst.as_mut_ptr(), sv0);
                    vst1q_f64(sin_dst.as_mut_ptr().add(2), sv1);
                    vst1q_f64(cos_dst.as_mut_ptr(), cv0);
                    vst1q_f64(cos_dst.as_mut_ptr().add(2), cv1);
                }
            } else {
                sin_cos_edge_slice_f64(&src[..4], &mut sin_dst[..4], &mut cos_dst[..4]);
            }

            src = &src[4..];
            sin_dst = &mut sin_dst[4..];
            cos_dst = &mut cos_dst[4..];
        }

        if src.len() >= 2 {
            // SAFETY: `src.len() >= 2` and output slices match `src.len()`.
            let x0 = unsafe { vld1q_f64(src.as_ptr()) };

            if all4_trig_nonzero(x0, x0) {
                let (sv0, _, cv0, _) = sin_cos_core_x2(
                    x0, x0, tk1, tk2, s13, s57, c13, c56, s0, s2, s4, s6, c0, c2, c4, one,
                    sign_mask,
                );
                // SAFETY: `sin_dst.len() >= 2` and `cos_dst.len() >= 2`.
                unsafe {
                    vst1q_f64(sin_dst.as_mut_ptr(), sv0);
                    vst1q_f64(cos_dst.as_mut_ptr(), cv0);
                }
            } else {
                sin_cos_edge_slice_f64(&src[..2], &mut sin_dst[..2], &mut cos_dst[..2]);
            }

            src = &src[2..];
            sin_dst = &mut sin_dst[2..];
            cos_dst = &mut cos_dst[2..];
        }
    }

    if !src.is_empty() {
        sin_cos_edge_slice_f64(src, sin_dst, cos_dst);
    }
}

// ============================================================================
// tanh_f64: 1024-elem L1 tile + power-of-2 fused exp(2|x|) + packed patch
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
    one: float64x2_t,
    half: float64x2_t,
    sign_mask: uint64x2_t,
) -> (float64x2_t, float64x2_t) {
    // SAFETY: NEON is mandatory on AArch64.
    // Every power-of-2 scaled intermediate matches `exp_core_f64(2*|x|)` bit-for-bit:
    //   `h = r / 2`, `p' = p / 2`, `poly' = 0.5 + p' = (1 + p) / 2`,
    //   `denom = fma(0.5, poly', 2^k) = 0.5 * (e + 1)` (exact because `* 2^k` has 0 rounding),
    //   `m = 1 - 1 / denom == 1 - 2 / (e + 1)` bit-for-bit.
    unsafe {
        let k0 = vrndnq_f64(vmulq_laneq_f64::<0>(ax0, k_hl));
        let k1 = vrndnq_f64(vmulq_laneq_f64::<0>(ax1, k_hl));

        let h0 = vfmsq_laneq_f64::<0>(vfmsq_laneq_f64::<1>(ax0, k0, k_hl), k0, k_lo_c1);
        let h1 = vfmsq_laneq_f64::<0>(vfmsq_laneq_f64::<1>(ax1, k1, k_hl), k1, k_lo_c1);

        let h2_0 = vmulq_f64(h0, h0);
        let h2_1 = vmulq_f64(h1, h1);
        let h4_0 = vmulq_f64(h2_0, h2_0);
        let h4_1 = vmulq_f64(h2_1, h2_1);

        let p01_0 = vfmaq_laneq_f64::<1>(one, h0, k_lo_c1);
        let p01_1 = vfmaq_laneq_f64::<1>(one, h1, k_lo_c1);
        let p23_0 = vfmaq_laneq_f64::<0>(c2, h0, c35);
        let p23_1 = vfmaq_laneq_f64::<0>(c2, h1, c35);
        let q0_0 = vfmaq_f64(p01_0, h2_0, p23_0);
        let q0_1 = vfmaq_f64(p01_1, h2_1, p23_1);

        let p45_0 = vfmaq_laneq_f64::<1>(c4, h0, c35);
        let p45_1 = vfmaq_laneq_f64::<1>(c4, h1, c35);
        let p67_0 = vfmaq_laneq_f64::<0>(c6, h0, c79);
        let p67_1 = vfmaq_laneq_f64::<0>(c6, h1, c79);
        let q1_0 = vfmaq_f64(p45_0, h2_0, p67_0);
        let q1_1 = vfmaq_f64(p45_1, h2_1, p67_1);
        let q_lo_0 = vfmaq_f64(q0_0, h4_0, q1_0);
        let q_lo_1 = vfmaq_f64(q0_1, h4_1, q1_1);

        let p89_0 = vfmaq_laneq_f64::<1>(c8, h0, c79);
        let p89_1 = vfmaq_laneq_f64::<1>(c8, h1, c79);
        let pab_0 = vfmaq_laneq_f64::<0>(ca, h0, cbd);
        let pab_1 = vfmaq_laneq_f64::<0>(ca, h1, cbd);
        let q2_0 = vfmaq_f64(p89_0, h2_0, pab_0);
        let q2_1 = vfmaq_f64(p89_1, h2_1, pab_1);

        let pcd_0 = vfmaq_laneq_f64::<1>(cc, h0, cbd);
        let pcd_1 = vfmaq_laneq_f64::<1>(cc, h1, cbd);
        let q_hi_0 = vfmaq_f64(q2_0, h4_0, pcd_0);
        let q_hi_1 = vfmaq_f64(q2_1, h4_1, pcd_1);

        let h8_0 = vmulq_f64(h4_0, h4_0);
        let h8_1 = vmulq_f64(h4_1, h4_1);
        let p0 = vfmaq_f64(h0, h2_0, vfmaq_f64(q_lo_0, h8_0, q_hi_0));
        let p1 = vfmaq_f64(h1, h2_1, vfmaq_f64(q_lo_1, h8_1, q_hi_1));

        let s0 = vreinterpretq_f64_u64(vshlq_n_u64::<52>(vreinterpretq_u64_f64(vaddq_f64(
            k0, bias,
        ))));
        let s1 = vreinterpretq_f64_u64(vshlq_n_u64::<52>(vreinterpretq_u64_f64(vaddq_f64(
            k1, bias,
        ))));

        let denom0 = vfmaq_f64(half, vaddq_f64(half, p0), s0);
        let denom1 = vfmaq_f64(half, vaddq_f64(half, p1), s1);

        let m0 = vsubq_f64(one, vdivq_f64(one, denom0));
        let m1 = vsubq_f64(one, vdivq_f64(one, denom1));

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

#[inline(always)]
unsafe fn pop_bit32(bits: &mut u32, base: usize, idxs_ptr: *mut u16, count: &mut usize) {
    let b = *bits;
    let tz = b.trailing_zeros() as usize;
    // SAFETY: Caller guarantees `*count <= 1024` and `idxs_ptr` has at least `1025` slots.
    unsafe {
        *idxs_ptr.add(*count) = (base + tz) as u16;
    }
    *count += usize::from(b != 0);
    *bits = b & b.wrapping_sub(1);
}

/// Element-level packed Padé patch across up to 1024 `f64`s from `u16` per-element
/// small flags (`flags[0..n_groups * 8]` chunks of 8 `u16` masks, `0xFFFF` or `0x0000`).
/// Compresses each 64-element group via NEON `uzp1.16b` + `addp.16b` into a 64-bit bitmask,
/// unpacks parallel `(lo32, hi32)` halves branchlessly in 5-step GPR bursts (eliminating
/// random trip-count mispredicts and store-forwarding stalls), and evaluates 4 small `f64`s
/// per SIMD iteration.
#[inline(never)]
fn tanh_patch_small_u16(src: &[f64], dst: &mut [f64], flags: &[[u16; 8]], n_groups: usize) {
    const BIT_WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

    assert_eq!(src.len(), dst.len());
    let len = src.len();
    assert!(len <= 1024);
    assert!(n_groups <= 16);
    assert!(n_groups * 8 <= flags.len());

    // Uninitialized stack index buffer (+1 slack slot for branchless zero-mask overwrites)
    // avoids a 2 KB `_bzero` per 1024-element tile.
    let mut idxs = MaybeUninit::<[u16; 1025]>::uninit();
    let idxs_ptr = idxs.as_mut_ptr().cast::<u16>();
    let flags_ptr = flags.as_ptr().cast::<u8>();
    let mut count = 0_usize;

    // SAFETY: NEON is mandatory on AArch64; `flags` holds at least `n_groups * 8` 16-byte
    // initialized chunks (`128` bytes per 64-element group), and `count <= 1024` always.
    unsafe {
        let weights = vld1q_u8(BIT_WEIGHTS.as_ptr());

        for g in 0..n_groups {
            let gp = flags_ptr.add(g * 128);
            let q0 = vld1q_u8(gp);
            let q1 = vld1q_u8(gp.add(16));
            let q2 = vld1q_u8(gp.add(32));
            let q3 = vld1q_u8(gp.add(48));
            let q4 = vld1q_u8(gp.add(64));
            let q5 = vld1q_u8(gp.add(80));
            let q6 = vld1q_u8(gp.add(96));
            let q7 = vld1q_u8(gp.add(112));

            let a0 = vandq_u8(vuzp1q_u8(q0, q1), weights);
            let a1 = vandq_u8(vuzp1q_u8(q2, q3), weights);
            let a2 = vandq_u8(vuzp1q_u8(q4, q5), weights);
            let a3 = vandq_u8(vuzp1q_u8(q6, q7), weights);

            let p01 = vpaddq_u8(a0, a1);
            let p23 = vpaddq_u8(a2, a3);
            let p0123 = vpaddq_u8(p01, p23);
            let packed = vpaddq_u8(p0123, p0123);

            let bits = if cfg!(target_endian = "little") {
                vgetq_lane_u64::<0>(vreinterpretq_u64_u8(packed))
            } else {
                let mut tmp = [0_u8; 8];
                vst1_u8(tmp.as_mut_ptr(), vget_low_u8(packed));
                u64::from_le_bytes(tmp)
            };

            if bits == 0 {
                continue;
            }

            let base_lo = g * 64;
            let base_hi = base_lo + 32;
            let mut lo = bits as u32;
            let mut hi = (bits >> 32) as u32;

            while (lo | hi) != 0 {
                pop_bit32(&mut lo, base_lo, idxs_ptr, &mut count);
                pop_bit32(&mut hi, base_hi, idxs_ptr, &mut count);
                pop_bit32(&mut lo, base_lo, idxs_ptr, &mut count);
                pop_bit32(&mut hi, base_hi, idxs_ptr, &mut count);
                pop_bit32(&mut lo, base_lo, idxs_ptr, &mut count);
                pop_bit32(&mut hi, base_hi, idxs_ptr, &mut count);
                pop_bit32(&mut lo, base_lo, idxs_ptr, &mut count);
                pop_bit32(&mut hi, base_hi, idxs_ptr, &mut count);
                pop_bit32(&mut lo, base_lo, idxs_ptr, &mut count);
                pop_bit32(&mut hi, base_hi, idxs_ptr, &mut count);
            }
        }
    }

    if count == 0 {
        return;
    }

    let t = black_box(&TANH_PADE_CONSTS);
    let small_b = load_f64x2(&t.small_b);
    let p3 = load_f64x2(&t.p3);
    let p2 = load_f64x2(&t.p2);
    let p1 = load_f64x2(&t.p1);
    let p0 = load_f64x2(&t.p0);
    let q4 = load_f64x2(&t.q4);
    let q3 = load_f64x2(&t.q3);
    let q2 = load_f64x2(&t.q2);
    let q1 = load_f64x2(&t.q1);
    let one = load_f64x2(&t.one);

    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();

    // SAFETY: NEON is mandatory on AArch64; `idxs_ptr[0..count]` were initialized above
    // with indices strictly `< len`.
    unsafe {
        let sign_mask = vdupq_n_u64(1_u64 << 63);
        let mut k = 0;

        while k + 4 <= count {
            let i0 = *idxs_ptr.add(k) as usize;
            let i1 = *idxs_ptr.add(k + 1) as usize;
            let i2 = *idxs_ptr.add(k + 2) as usize;
            let i3 = *idxs_ptr.add(k + 3) as usize;

            let x0 = vcombine_f64(vld1_f64(src_ptr.add(i0)), vld1_f64(src_ptr.add(i1)));
            let x1 = vcombine_f64(vld1_f64(src_ptr.add(i2)), vld1_f64(src_ptr.add(i3)));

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

            let y0 = vbslq_f64(sign_mask, x0, m0);
            let y1 = vbslq_f64(sign_mask, x1, m1);

            // `hi32 <= 0x3fe3_3333` implies `|x| <= 0.6` except in a ~1e-10 band;
            // checking all 4 lanes via one `uminv` avoids loading old `dst` values.
            if vminvq_u32(vreinterpretq_u32_u64(vandq_u64(is_s0, is_s1))) == u32::MAX {
                *dst_ptr.add(i0) = vgetq_lane_f64::<0>(y0);
                *dst_ptr.add(i1) = vgetq_lane_f64::<1>(y0);
                *dst_ptr.add(i2) = vgetq_lane_f64::<0>(y1);
                *dst_ptr.add(i3) = vgetq_lane_f64::<1>(y1);
            } else {
                if vgetq_lane_u64::<0>(is_s0) != 0 {
                    *dst_ptr.add(i0) = vgetq_lane_f64::<0>(y0);
                }
                if vgetq_lane_u64::<1>(is_s0) != 0 {
                    *dst_ptr.add(i1) = vgetq_lane_f64::<1>(y0);
                }
                if vgetq_lane_u64::<0>(is_s1) != 0 {
                    *dst_ptr.add(i2) = vgetq_lane_f64::<0>(y1);
                }
                if vgetq_lane_u64::<1>(is_s1) != 0 {
                    *dst_ptr.add(i3) = vgetq_lane_f64::<1>(y1);
                }
            }

            k += 4;
        }

        while k < count {
            let i0 = *idxs_ptr.add(k) as usize;
            let x = *src_ptr.add(i0);

            if x.abs() <= 0.6 {
                *dst_ptr.add(i0) = scalar::tanh_edge_f64(x);
            }

            k += 1;
        }
    }
}

/// Process an L1-resident tile of up to 128 8-element chunks (`<= 1024` `f64`s =
/// `8 KB` src + `8 KB` dst). Streams 16-byte `u16x8` small-lane flags directly into an
/// L1-resident buffer with zero cross-domain SIMD->GPR transfers and zero stack spills.
#[inline(never)]
fn tanh_tile_1024_f64(src_tile: &[[f64; 8]], dst_tile: &mut [[f64; 8]]) {
    const MED_SPAN: u32 = TANH_SAT_HI32 - TANH_SMALL_HI32;

    let tile_len = src_tile.len();
    assert_eq!(tile_len, dst_tile.len());
    assert!(tile_len <= 128);

    if tile_len == 0 {
        return;
    }

    let mut flags = MaybeUninit::<[[u16; 8]; 128]>::uninit();
    let flags_ptr = flags.as_mut_ptr().cast::<[u16; 8]>();
    let mut idx = 0;

    while idx < tile_len {
        let mut hit_all_small = false;

        // Load all 16 constants once per tile (reloaded only after a cold break).
        let t = black_box(&TANH_EXP_CONSTS);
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
        let one = load_f64x2(&t.one);
        let half = load_f64x2(&t.half);
        let sign_mask = load_u64x2(&t.sign_mask);
        let small_v = load_u32x4(&t.small_hi32);

        while idx < tile_len {
            let sc = &src_tile[idx];
            let dc = &mut dst_tile[idx];

            // SAFETY: `sc` holds 8 `f64`s and `flags_ptr.add(idx)` is within `0..128`.
            // Compute all four `|x|` up front so `hi32_pair(ax2, ax3)` needs no `bic.4s`;
            // store the 16-byte `u16x8` small-lane mask immediately so `h01, h23` die before `exp`.
            let (mut x0, x1, ax0, ax1, ax2, ax3, mx, p_src) = unsafe {
                let p = sc.as_ptr();
                let x0 = vld1q_f64(p);
                let x1 = vld1q_f64(p.add(2));
                let ax2 = vabsq_f64(vld1q_f64(p.add(4)));
                let ax3 = vabsq_f64(vld1q_f64(p.add(6)));

                let ax0 = vabsq_f64(x0);
                let ax1 = vabsq_f64(x1);
                let h01 = hi32_pair(ax0, ax1);
                let h23 = hi32_pair(ax2, ax3);
                let mx = vmaxvq_u32(vmaxq_u32(h01, h23));

                let c01 = vcleq_u32(h01, small_v);
                let c23 = vcleq_u32(h23, small_v);
                let c16 = vuzp1q_u16(vreinterpretq_u16_u32(c01), vreinterpretq_u16_u32(c23));
                vst1q_u16(flags_ptr.add(idx).cast::<u16>(), c16);

                (x0, x1, ax0, ax1, ax2, ax3, mx, p)
            };

            if mx.wrapping_sub(TANH_SMALL_HI32) >= MED_SPAN {
                hit_all_small = mx < TANH_SMALL_HI32;
                break;
            }

            // SAFETY: Zero-instruction fence ensures `c01, c23, c16` finish before half 1 begins.
            unsafe {
                asm!(
                    "/* {0:v} */",
                    inout(vreg) x0,
                    options(nomem, nostack, preserves_flags),
                );
            }

            let (y0, y1) = tanh_med_x2(
                x0, x1, ax0, ax1, k_hl, k_lo_c1, c35, c79, cbd, c2, c4, c6, c8, ca, cc, bias, one,
                half, sign_mask,
            );
            // SAFETY: `dc` holds 8 `f64`s; comment-only zero-instruction fence separates
            // half 1 and half 2 and prevents CSE from keeping raw `(x2, x3)` live across
            // half 1 without reading or writing any memory through `p2`.
            #[allow(clippy::pointers_in_nomem_asm_block)]
            let (ax2, ax3, p_half2) = unsafe {
                let q = dc.as_mut_ptr();
                vst1q_f64(q, y0);
                vst1q_f64(q.add(2), y1);

                let (mut a2, mut a3, mut p2) = (ax2, ax3, p_src);
                asm!(
                    "/* {0:v} {1:v} {2:v} {3:v} {4} */",
                    in(vreg) y0,
                    in(vreg) y1,
                    inout(vreg) a2,
                    inout(vreg) a3,
                    inout(reg) p2,
                    options(nomem, nostack, preserves_flags),
                );
                (a2, a3, p2)
            };

            // SAFETY: `p_half2 == sc.as_ptr()` holds 8 `f64`s in L1D; reloading `(x2, x3)`
            // right before sign copy avoids both `bic.4s` and register spills.
            let (x2, x3) = unsafe { (vld1q_f64(p_half2.add(4)), vld1q_f64(p_half2.add(6))) };
            let (y2, y3) = tanh_med_x2(
                x2, x3, ax2, ax3, k_hl, k_lo_c1, c35, c79, cbd, c2, c4, c6, c8, ca, cc, bias, one,
                half, sign_mask,
            );
            // SAFETY: `dc` holds 8 `f64`s.
            unsafe {
                let q = dc.as_mut_ptr();
                vst1q_f64(q.add(4), y2);
                vst1q_f64(q.add(6), y3);
            }

            idx += 1;
        }

        if idx < tile_len {
            // SAFETY: `idx < tile_len <= 128`; clear flags for the exact-handled chunk.
            unsafe {
                *flags_ptr.add(idx) = [0_u16; 8];
            }

            if hit_all_small {
                tanh_small_chunk8_f64(&src_tile[idx], &mut dst_tile[idx]);
            } else {
                tanh_edge_slice_f64(&src_tile[idx], &mut dst_tile[idx]);
            }

            idx += 1;
        }
    }

    let n_groups = tile_len.div_ceil(8);
    let padded_chunks = n_groups * 8;

    // Zero any trailing chunks in the final 64-element group (only runs on partial end tiles).
    for pad in tile_len..padded_chunks {
        // SAFETY: `pad < padded_chunks <= 128`.
        unsafe {
            *flags_ptr.add(pad) = [0_u16; 8];
        }
    }

    // SAFETY: `flags_ptr[0..padded_chunks]` were all initialized above.
    let flags_init = unsafe { core::slice::from_raw_parts(flags_ptr, padded_chunks) };
    tanh_patch_small_u16(
        src_tile.as_flattened(),
        dst_tile.as_flattened_mut(),
        flags_init,
        n_groups,
    );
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
        tanh_tail_f64(src_rem, dst_rem);
    }
}

/// Vectorized 4-wide (`2 × float64x2_t`) and 2-wide (`float64x2_t`) tail path for `tanh_f64`.
#[inline]
fn tanh_tail_f64(mut src: &[f64], mut dst: &mut [f64]) {
    if src.len() >= 2 {
        let t = black_box(&TANH_EXP_CONSTS);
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
        let one = load_f64x2(&t.one);
        let half = load_f64x2(&t.half);
        let sign_mask = load_u64x2(&t.sign_mask);

        if src.len() >= 4 {
            // SAFETY: NEON is mandatory on AArch64; `src.len() >= 4` and `dst.len() >= 4`.
            let (x0, x1, ax0, ax1, mn, mx) = unsafe {
                let x0 = vld1q_f64(src.as_ptr());
                let x1 = vld1q_f64(src.as_ptr().add(2));
                let ax0 = vabsq_f64(x0);
                let ax1 = vabsq_f64(x1);
                let h01 = hi32_pair(ax0, ax1);
                (x0, x1, ax0, ax1, vminvq_u32(h01), vmaxvq_u32(h01))
            };

            if mx < TANH_SMALL_HI32 {
                let y0 = tanh_small_x1(x0, sign_mask);
                let y1 = tanh_small_x1(x1, sign_mask);
                // SAFETY: `dst.len() >= 4`.
                unsafe {
                    vst1q_f64(dst.as_mut_ptr(), y0);
                    vst1q_f64(dst.as_mut_ptr().add(2), y1);
                }
            } else if mn > TANH_SMALL_HI32 && mx < TANH_SAT_HI32 {
                let (y0, y1) = tanh_med_x2(
                    x0, x1, ax0, ax1, k_hl, k_lo_c1, c35, c79, cbd, c2, c4, c6, c8, ca, cc, bias,
                    one, half, sign_mask,
                );
                // SAFETY: `dst.len() >= 4`.
                unsafe {
                    vst1q_f64(dst.as_mut_ptr(), y0);
                    vst1q_f64(dst.as_mut_ptr().add(2), y1);
                }
            } else {
                tanh_edge_slice_f64(&src[..4], &mut dst[..4]);
            }

            src = &src[4..];
            dst = &mut dst[4..];
        }

        if src.len() >= 2 {
            // SAFETY: NEON is mandatory on AArch64; `src.len() >= 2` and `dst.len() >= 2`.
            let (x0, ax0, mn, mx) = unsafe {
                let x0 = vld1q_f64(src.as_ptr());
                let ax0 = vabsq_f64(x0);
                let h01 = hi32_pair(ax0, ax0);
                (x0, ax0, vminvq_u32(h01), vmaxvq_u32(h01))
            };

            if mx < TANH_SMALL_HI32 {
                let y0 = tanh_small_x1(x0, sign_mask);
                // SAFETY: `dst.len() >= 2`.
                unsafe {
                    vst1q_f64(dst.as_mut_ptr(), y0);
                }
            } else if mn > TANH_SMALL_HI32 && mx < TANH_SAT_HI32 {
                let (y0, _) = tanh_med_x2(
                    x0, x0, ax0, ax0, k_hl, k_lo_c1, c35, c79, cbd, c2, c4, c6, c8, ca, cc, bias,
                    one, half, sign_mask,
                );
                // SAFETY: `dst.len() >= 2`.
                unsafe {
                    vst1q_f64(dst.as_mut_ptr(), y0);
                }
            } else {
                tanh_edge_slice_f64(&src[..2], &mut dst[..2]);
            }

            src = &src[2..];
            dst = &mut dst[2..];
        }
    }

    if !src.is_empty() {
        tanh_edge_slice_f64(src, dst);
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

//! Bit-identical cross-ISA `<= 1 ULP` pure-Rust scalar math facade.
//!
//! Uses strictly IEEE-754 exact operations (`+`, `-`, `*`, `/`, `sqrt`,
//! single-rounding `mul_add`) with the exact same polynomials, Cody–Waite /
//! Payne–Hanek range reductions, and constants as `broomstick-simd::elem`.
//!
//! Eliminates OS `libm` drift (`macOS libSystem` vs. `Linux glibc` vs.
//! `Windows UCRT`) so mixed-host distributed sweeps and adaptive transient
//! solvers produce bit-identical results across Apple Silicon ARM64 and
//! AMD/Intel x86_64 (`#![no_std]`, `#![forbid(unsafe_code)]`).

use crate::Arithmetic;
use crate::compensated::DoubleDouble;
use crate::no_std_math;

const EXP_LIMIT_F64: f64 = 708.0;
const LN2_HI_F64: f64 = f64::from_bits(0x3fe6_2e42_fefa_3800);
const LN2_LO_F64: f64 = f64::from_bits(0x3d2e_f357_93c7_6730);
const LOG2_E_F64: f64 = core::f64::consts::LOG2_E;
const PIO2_1_F64: f64 = f64::from_bits(0x3ff9_21fb_5440_0000);
const PIO2_2_F64: f64 = f64::from_bits(0x3dd0_b461_1a60_0000);
const PIO2_3_F64: f64 = f64::from_bits(0x3ba3_198a_2e03_7073);
const FRAC_2_PI_F64: f64 = core::f64::consts::FRAC_2_PI;
const TRIG_LIMIT_F64: f64 = 524_288.0;
const TWO_POW_54: f64 = f64::from_bits((1023 + 54) << 52);
const TWO_POW_NEG_512: f64 = f64::from_bits((1023 - 512) << 52);
const TWO_POW_POS_512: f64 = f64::from_bits((1023 + 512) << 52);

const EXP_LIMIT_F32: f32 = 87.0;
const LN2_HI_F32: f32 = f32::from_bits(0x3f31_7200);
const LN2_LO_F32: f32 = f32::from_bits(0x35bf_be8e);
const LN2_LO2_F32: f32 = f32::from_bits(0x2977_9abd);
const LOG2_E_F32: f32 = core::f32::consts::LOG2_E;
const PIO2_1_F32: f32 = f32::from_bits(0x3fc9_0800);
const PIO2_2_F32: f32 = f32::from_bits(0x397b_5000);
const PIO2_3_F32: f32 = f32::from_bits(0x3288_85a3);
const FRAC_2_PI_F32: f32 = core::f32::consts::FRAC_2_PI;
const TRIG_LIMIT_F32: f32 = 2_048.0;

#[inline(always)]
fn fma_f64(a: f64, b: f64, c: f64) -> f64 {
    Arithmetic::mul_add(a, b, c)
}

#[inline(always)]
fn fma_f32(a: f32, b: f32, c: f32) -> f32 {
    Arithmetic::mul_add(a, b, c)
}

#[inline(always)]
fn round_nearest_f64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.round_ties_even()
    }

    #[cfg(not(feature = "std"))]
    {
        no_std_math::f64_round_ties_even(x)
    }
}

#[inline(always)]
fn round_nearest_f32(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        x.round_ties_even()
    }

    #[cfg(not(feature = "std"))]
    {
        no_std_math::f32_round_ties_even(x)
    }
}

#[inline(always)]
fn exp2_int_f64(k: f64) -> f64 {
    let shifted = k + 4_503_599_627_371_519.0; // 2^52 + 1023
    f64::from_bits(shifted.to_bits() << 52)
}

#[inline(always)]
fn exp2_int_f32(k: f32) -> f32 {
    let shifted = k + 8_388_735.0; // 2^23 + 127
    f32::from_bits(shifted.to_bits() << 23)
}

#[inline(always)]
fn exp2_normal_i32_f64(k: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&k));
    f64::from_bits(((k + 1023) as u64) << 52)
}

#[inline(always)]
fn exp_m1_poly_f64(r: f64) -> f64 {
    let r2 = r * r;
    let r4 = r2 * r2;
    let r8 = r4 * r4;

    let p01 = fma_f64(r, 1.0 / 6.0, 0.5);
    let p23 = fma_f64(r, 1.0 / 120.0, 1.0 / 24.0);
    let p45 = fma_f64(r, 1.0 / 5_040.0, 1.0 / 720.0);
    let p67 = fma_f64(r, 1.0 / 362_880.0, 1.0 / 40_320.0);
    let p89 = fma_f64(r, 1.0 / 39_916_800.0, 1.0 / 3_628_800.0);
    let pab = fma_f64(r, 1.0 / 6_227_020_800.0, 1.0 / 479_001_600.0);
    let pcd = fma_f64(r, 1.0 / 1_307_674_368_000.0, 1.0 / 87_178_291_200.0);

    let q0 = fma_f64(r2, p23, p01);
    let q1 = fma_f64(r2, p67, p45);
    let q2 = fma_f64(r2, pab, p89);
    let q = fma_f64(r8, fma_f64(r4, pcd, q2), fma_f64(r4, q1, q0));

    fma_f64(r2, q, r)
}

#[inline(always)]
fn exp_core_f64(x: f64) -> f64 {
    let k = round_nearest_f64(x * LOG2_E_F64);
    let nk = -k;
    let r = fma_f64(nk, LN2_LO_F64, fma_f64(nk, LN2_HI_F64, x));
    let poly = 1.0 + exp_m1_poly_f64(r);

    poly * exp2_int_f64(k)
}

#[inline(always)]
fn ln_m_poly_f64(z: f64) -> f64 {
    let z2 = z * z;
    let z4 = z2 * z2;

    let p01 = fma_f64(z, 1.0 / 5.0, 1.0 / 3.0);
    let p23 = fma_f64(z, 1.0 / 9.0, 1.0 / 7.0);
    let p45 = fma_f64(z, 1.0 / 13.0, 1.0 / 11.0);
    let p67 = fma_f64(z, 1.0 / 17.0, 1.0 / 15.0);
    let p89 = fma_f64(z, 1.0 / 21.0, 1.0 / 19.0);

    let q0 = fma_f64(z2, p23, p01);
    let q1 = fma_f64(z2, p67, p45);

    (2.0 * z) * fma_f64(z4, fma_f64(z4, p89, q1), q0)
}

#[inline(always)]
fn frexp_sqrt2_f64(x: f64) -> (f64, f64) {
    let bits = x.to_bits();
    let mut ef = ((bits >> 52) as i32 - 1023) as f64;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);

    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        ef += 1.0;
    }

    (ef, m)
}

#[inline(always)]
fn ln_core_f64(x: f64) -> f64 {
    let (ef, m) = frexp_sqrt2_f64(x);
    let f = m - 1.0;
    let s = f / (2.0 + f);
    let poly = ln_m_poly_f64(s * s);
    let hfsq = (0.5 * f) * f;
    let corr = fma_f64(ef, LN2_LO_F64, s * (hfsq + poly));

    fma_f64(ef, LN2_HI_F64, f - (hfsq - corr))
}

#[inline(always)]
fn ln_1p_core_f64(x: f64) -> f64 {
    if x == 0.0 {
        return x;
    }

    let ax = x.abs();
    let is_small = ax <= 0.29;
    let u_raw = 1.0 + x;
    let u = if is_small { 1.0 } else { u_raw };
    let (ef_gen, m_gen) = frexp_sqrt2_f64(u);
    let ef = if is_small { 0.0 } else { ef_gen };
    let f = if is_small { x } else { m_gen - 1.0 };

    let c = if ax >= 1.0 {
        (x - u_raw) + 1.0
    } else {
        (1.0 - u_raw) + x
    };
    let c_over_u = if is_small { 0.0 } else { c / u };

    let s = f / (2.0 + f);
    let poly = ln_m_poly_f64(s * s);
    let hfsq = (0.5 * f) * f;
    let corr = fma_f64(ef, LN2_LO_F64, s * (hfsq + poly)) + c_over_u;

    fma_f64(ef, LN2_HI_F64, f - (hfsq - corr))
}

#[inline(always)]
fn exp_m1_poly_f32(r: f32) -> f32 {
    let r2 = r * r;
    let r4 = r2 * r2;

    let p01 = fma_f32(r, 1.0 / 6.0, 0.5);
    let p23 = fma_f32(r, 1.0 / 120.0, 1.0 / 24.0);
    let p45 = fma_f32(r, 1.0 / 5_040.0, 1.0 / 720.0);
    let p67 = fma_f32(r, 1.0 / 362_880.0, 1.0 / 40_320.0);

    let q = fma_f32(r4, fma_f32(r2, p67, p45), fma_f32(r2, p23, p01));

    fma_f32(r2, q, r)
}

#[inline(always)]
fn exp_core_f32(x: f32) -> f32 {
    let k = round_nearest_f32(x * LOG2_E_F32);
    let nk = -k;
    let r = fma_f32(
        nk,
        LN2_LO2_F32,
        fma_f32(nk, LN2_LO_F32, fma_f32(nk, LN2_HI_F32, x)),
    );
    let poly = 1.0 + exp_m1_poly_f32(r);

    poly * exp2_int_f32(k)
}

#[inline(always)]
fn ln_m_poly_f32(z: f32) -> f32 {
    let z2 = z * z;
    let p01 = fma_f32(z, 1.0 / 5.0, 1.0 / 3.0);
    let p23 = fma_f32(z, 1.0 / 9.0, 1.0 / 7.0);

    (2.0 * z) * fma_f32(z2, p23, p01)
}

#[inline(always)]
fn frexp_sqrt2_f32(x: f32) -> (f32, f32) {
    let bits = x.to_bits();
    let mut ef = ((bits >> 23) as i32 - 127) as f32;
    let mut m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);

    if m > core::f32::consts::SQRT_2 {
        m *= 0.5;
        ef += 1.0;
    }

    (ef, m)
}

#[inline(always)]
fn ln_core_f32(x: f32) -> f32 {
    let (ef, m) = frexp_sqrt2_f32(x);
    let f = m - 1.0;
    let s = f / (2.0 + f);
    let poly = ln_m_poly_f32(s * s);
    let hfsq = (0.5 * f) * f;
    let corr = fma_f32(ef, LN2_LO_F32, s * (hfsq + poly));

    fma_f32(ef, LN2_HI_F32, f - (hfsq - corr))
}

#[inline(always)]
fn ln_1p_core_f32(x: f32) -> f32 {
    if x == 0.0 {
        return x;
    }

    let ax = x.abs();
    let is_small = ax <= 0.29;
    let u_raw = 1.0 + x;
    let u = if is_small { 1.0 } else { u_raw };
    let (ef_gen, m_gen) = frexp_sqrt2_f32(u);
    let ef = if is_small { 0.0 } else { ef_gen };
    let f = if is_small { x } else { m_gen - 1.0 };

    let c = if ax >= 1.0 {
        (x - u_raw) + 1.0
    } else {
        (1.0 - u_raw) + x
    };
    let c_over_u = if is_small { 0.0 } else { c / u };

    let s = f / (2.0 + f);
    let poly = ln_m_poly_f32(s * s);
    let hfsq = (0.5 * f) * f;
    let corr = fma_f32(ef, LN2_LO_F32, s * (hfsq + poly)) + c_over_u;

    fma_f32(ef, LN2_HI_F32, f - (hfsq - corr))
}

// ============================================================================
// Deterministic Cross-ISA f64 Primitives (<= 1 ULP, Bit-Identical with SIMD)
// ============================================================================

/// Cross-ISA deterministic `exp(x)` (`<= 1 ULP`, bit-identical with `broomstick-simd::elem`).
#[inline]
#[must_use]
pub fn exp_f64(x: f64) -> f64 {
    if x.abs() <= EXP_LIMIT_F64 {
        return exp_core_f64(x);
    }

    if x.is_nan() {
        return f64::NAN;
    }

    if x > 709.782_712_893_384 {
        return f64::INFINITY;
    }

    if x < -745.133_219_101_941_2 {
        return 0.0;
    }

    let k = round_nearest_f64(x * LOG2_E_F64);
    let ki = k as i32;
    let r = fma_f64(-k, LN2_LO_F64, fma_f64(-k, LN2_HI_F64, x));
    let val = 1.0 + exp_m1_poly_f64(r);

    if ki > 1020 {
        (val * exp2_normal_i32_f64(ki - 512)) * TWO_POW_POS_512
    } else if ki < -1020 {
        (val * exp2_normal_i32_f64(ki + 512)) * TWO_POW_NEG_512
    } else {
        val * exp2_normal_i32_f64(ki)
    }
}

/// Cross-ISA deterministic `exp(x) - 1` (`<= 1 ULP`, bit-identical with `broomstick-simd::elem`).
#[inline]
#[must_use]
pub fn expm1_f64(x: f64) -> f64 {
    let ax = x.abs();

    if ax <= EXP_LIMIT_F64 {
        if x == 0.0 {
            return x;
        }

        let is_small = ax <= 0.55;
        let k = if is_small {
            0.0
        } else {
            round_nearest_f64(x * LOG2_E_F64)
        };
        let nk = -k;
        let r = if is_small {
            x
        } else {
            fma_f64(nk, LN2_LO_F64, fma_f64(nk, LN2_HI_F64, x))
        };
        let p = exp_m1_poly_f64(r);

        if is_small {
            return p;
        }

        let s = exp2_int_f64(k);

        return if k <= -54.0 {
            -1.0
        } else if k >= 54.0 {
            fma_f64(s, p, s)
        } else {
            fma_f64(s, p, s - 1.0)
        };
    }

    if x.is_nan() {
        return f64::NAN;
    }

    if x > 709.782_712_893_384 {
        return f64::INFINITY;
    }

    if x < -40.0 {
        return -1.0;
    }

    exp_f64(x) - 1.0
}

/// Cross-ISA deterministic `ln(x)` (`<= 1 ULP`, bit-identical with `broomstick-simd::elem`).
#[inline]
#[must_use]
pub fn ln_f64(x: f64) -> f64 {
    if (f64::MIN_POSITIVE..=f64::MAX).contains(&x) {
        return ln_core_f64(x);
    }

    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }

    if x == 0.0 {
        return f64::NEG_INFINITY;
    }

    if x.is_infinite() {
        return f64::INFINITY;
    }

    // Positive subnormal: normalize without rounding and compensate in DoubleDouble.
    let shifted = x * TWO_POW_54;
    let ln_s = ln_core_f64(shifted);
    let adjust = DoubleDouble::from(-54.0)
        * DoubleDouble::new(core::f64::consts::LN_2, 2.319_046_813_846_299_6e-17);

    (DoubleDouble::from(ln_s) + adjust).rounded()
}

/// Cross-ISA deterministic `ln(1 + x)` (`<= 1 ULP`, bit-identical with `broomstick-simd::elem`).
#[inline]
#[must_use]
pub fn ln_1p_f64(x: f64) -> f64 {
    if x > -1.0 && x <= 1.0e300 {
        return ln_1p_core_f64(x);
    }

    if x.is_nan() || x < -1.0 {
        return f64::NAN;
    }

    if x == -1.0 {
        return f64::NEG_INFINITY;
    }

    if x.is_infinite() {
        return f64::INFINITY;
    }

    ln_core_f64(x)
}

/// Cross-ISA deterministic `(sin(x), cos(x))` (`<= 1 ULP`, bit-identical with `broomstick-simd::elem`,
/// using pure-Rust 128-bit Payne–Hanek reduction for large angles).
#[inline]
#[must_use]
pub fn sin_cos_f64(x: f64) -> (f64, f64) {
    if x.abs() <= TRIG_LIMIT_F64 {
        let k = round_nearest_f64(x * FRAC_2_PI_F64);
        let nk = -k;
        let r = if k == 0.0 {
            x
        } else {
            fma_f64(
                nk,
                PIO2_3_F64,
                fma_f64(nk, PIO2_2_F64, fma_f64(nk, PIO2_1_F64, x)),
            )
        };

        let r2 = r * r;
        let r4 = r2 * r2;
        let r8 = r4 * r4;

        let s01 = fma_f64(r2, 1.0 / 120.0, -1.0 / 6.0);
        let s23 = fma_f64(r2, 1.0 / 362_880.0, -1.0 / 5_040.0);
        let s45 = fma_f64(r2, 1.0 / 6_227_020_800.0, -1.0 / 39_916_800.0);
        let s67 = fma_f64(r2, 1.0 / 355_687_428_096_000.0, -1.0 / 1_307_674_368_000.0);
        let ps = fma_f64(r8, fma_f64(r4, s67, s45), fma_f64(r4, s23, s01));
        let s = fma_f64(r * r2, ps, r);

        let c01 = fma_f64(r2, -1.0 / 720.0, 1.0 / 24.0);
        let c23 = fma_f64(r2, -1.0 / 3_628_800.0, 1.0 / 40_320.0);
        let c45 = fma_f64(r2, -1.0 / 87_178_291_200.0, 1.0 / 479_001_600.0);
        let c6 = 1.0 / 20_922_789_888_000.0;
        let pc = fma_f64(r8, fma_f64(r4, c6, c45), fma_f64(r4, c23, c01));
        let c = fma_f64(r4, pc, fma_f64(r2, -0.5, 1.0));

        let q = (k as i64) & 3;
        let (sin_raw, cos_v) = match q {
            0 => (s, c),
            1 => (c, -s),
            2 => (-s, -c),
            _ => (-c, s),
        };
        let sin_v = if x == 0.0 { x } else { sin_raw };

        return (sin_v, cos_v);
    }

    if !x.is_finite() {
        return (f64::NAN, f64::NAN);
    }

    no_std_math::f64_sin_cos(x)
}

/// Cross-ISA deterministic `sin(x)`.
#[inline]
#[must_use]
pub fn sin_f64(x: f64) -> f64 {
    sin_cos_f64(x).0
}

/// Cross-ISA deterministic `cos(x)`.
#[inline]
#[must_use]
pub fn cos_f64(x: f64) -> f64 {
    sin_cos_f64(x).1
}

/// Cross-ISA deterministic `tanh(x)` (`<= 1 ULP`, bit-identical with `broomstick-simd::elem`).
#[inline]
#[must_use]
pub fn tanh_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }

    let ax = x.abs();

    if ax >= 20.0 {
        return 1.0_f64.copysign(x);
    }

    if ax <= 0.6 {
        let z = ax * ax;
        let p = fma_f64(
            z,
            fma_f64(
                z,
                fma_f64(z, -4.933_338_266_671_6e-7, -0.000_293_040_293_040_293_04),
                -0.022_222_222_222_222_223,
            ),
            -1.0 / 3.0,
        );
        let q = fma_f64(
            z,
            fma_f64(
                z,
                fma_f64(
                    z,
                    fma_f64(z, 4.933_338_266_671_6e-7, 0.000_310_800_310_800_310_8),
                    0.025_641_025_641_025_64,
                ),
                0.466_666_666_666_666_7,
            ),
            1.0,
        );
        let mag = fma_f64(ax * z, p / q, ax);

        return mag.copysign(x);
    }

    let e = exp_core_f64(2.0 * ax);
    (1.0 - 2.0 / (e + 1.0)).copysign(x)
}

/// Cross-ISA deterministic `sqrt(x)` (correctly rounded IEEE-754 `0.5 ULP`).
#[inline]
#[must_use]
pub fn sqrt_f64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }

    #[cfg(not(feature = "std"))]
    {
        no_std_math::f64_sqrt(x)
    }
}

/// Cross-ISA deterministic `1 / sqrt(x)` (`<= 1 ULP`, bit-identical with `broomstick-simd::elem`).
#[inline]
#[must_use]
pub fn recip_sqrt_f64(x: f64) -> f64 {
    let s = sqrt_f64(x);
    let r = 1.0 / s;

    if x > 0.0 && x < 1.0e300 {
        let err_div = fma_f64(-s, r, 1.0);
        let err_sq = fma_f64(-s, s, x);
        let corr = fma_f64(-0.5 * r, err_sq * r, err_div);
        fma_f64(r, corr, r)
    } else {
        r
    }
}

/// Cross-ISA deterministic compact-model `limexp(x, x_max)` (`<= 1 ULP`, bit-identical with `broomstick-simd::elem`).
#[inline]
#[must_use]
pub fn limexp_f64(x: f64, x_max: f64) -> f64 {
    if x.is_nan() || x_max.is_nan() {
        return f64::NAN;
    }

    if x <= x_max {
        exp_f64(x)
    } else if x.is_infinite() {
        f64::INFINITY
    } else {
        let em = DoubleDouble::from(x_max).exp();
        let d = x - x_max;

        if d.is_infinite() {
            return f64::INFINITY;
        }

        let frac = d / (1.0 + d);
        let poly_tail = fma_f64(0.5 * d, frac, 1.0 + d);

        fma_f64(em.rounded(), poly_tail, em.lo() * poly_tail)
    }
}

/// Cross-ISA deterministic `softplus(x) = ln(1 + exp(x))` (`<= 1 ULP`, bit-identical with `broomstick-simd::elem`).
#[inline]
#[must_use]
pub fn softplus_f64(x: f64) -> f64 {
    let ax = x.abs();

    if ax <= EXP_LIMIT_F64 {
        let e = exp_core_f64(-ax);
        let ln_term = ln_1p_core_f64(e);
        let max_x_0 = if x > 0.0 { x } else { 0.0 };

        return max_x_0 + ln_term;
    }

    if x.is_nan() {
        return f64::NAN;
    }

    if x >= 37.0 {
        return x;
    }

    exp_f64(x)
}

/// Cross-ISA deterministic `pow(x, y)` (`<= 1 ULP`, using `DoubleDouble` log/exp
/// for finite positive bases and exact IEEE-754 special-value semantics).
#[inline]
#[must_use]
pub fn pow_f64(x: f64, y: f64) -> f64 {
    if y == 0.0 || x == 1.0 {
        return 1.0;
    }

    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }

    if y == 1.0 {
        return x;
    }

    if y == 2.0 {
        return x * x;
    }

    if y == 0.5 && x >= 0.0 {
        return sqrt_f64(x);
    }

    if x.is_finite() && y.is_finite() && x > 0.0 {
        let prod = DoubleDouble::from(y) * DoubleDouble::from(x).ln();
        let p = prod.rounded();

        if p > 709.782_712_893_384 {
            return f64::INFINITY;
        }

        if p < -745.133_219_101_941_2 {
            return 0.0;
        }

        // Handle subnormal output region (-745..-708) via DoubleDouble shift.
        if p < -708.0 {
            let shifted = prod
                + DoubleDouble::from(512.0)
                    * DoubleDouble::new(core::f64::consts::LN_2, 2.319_046_813_846_299_6e-17);
            return shifted.exp().rounded() * TWO_POW_NEG_512;
        }

        return prod.exp().rounded();
    }

    no_std_math::f64_powf(x, y)
}

/// Cross-ISA deterministic `atan2(y, x)` (`<= 1 ULP`, evaluated via `DoubleDouble::atan2`).
#[inline]
#[must_use]
pub fn atan2_f64(y: f64, x: f64) -> f64 {
    if y.is_finite() && x.is_finite() && y != 0.0 && x != 0.0 {
        return DoubleDouble::from(y).atan2(DoubleDouble::from(x)).rounded();
    }

    no_std_math::f64_atan2(y, x)
}

// ============================================================================
// Deterministic Cross-ISA f32 Primitives (<= 1 ULP, Bit-Identical with SIMD)
// ============================================================================

/// Cross-ISA deterministic `exp(x)` for `f32` (`<= 1 ULP`, bit-identical with `broomstick-simd::elem`).
#[inline]
#[must_use]
pub fn exp_f32(x: f32) -> f32 {
    if x.abs() <= EXP_LIMIT_F32 {
        exp_core_f32(x)
    } else {
        exp_f64(f64::from(x)) as f32
    }
}

/// Cross-ISA deterministic `exp(x) - 1` for `f32` (`<= 1 ULP`, bit-identical with `broomstick-simd::elem`).
#[inline]
#[must_use]
pub fn expm1_f32(x: f32) -> f32 {
    let ax = x.abs();

    if ax <= EXP_LIMIT_F32 {
        if x == 0.0 {
            return x;
        }

        let is_small = ax <= 0.55;
        let k = if is_small {
            0.0
        } else {
            round_nearest_f32(x * LOG2_E_F32)
        };
        let nk = -k;
        let r = if is_small {
            x
        } else {
            fma_f32(
                nk,
                LN2_LO2_F32,
                fma_f32(nk, LN2_LO_F32, fma_f32(nk, LN2_HI_F32, x)),
            )
        };
        let p = exp_m1_poly_f32(r);

        if is_small {
            return p;
        }

        let s = exp2_int_f32(k);

        return if k <= -25.0 {
            -1.0
        } else if k >= 25.0 {
            fma_f32(s, p, s)
        } else {
            fma_f32(s, p, s - 1.0)
        };
    }

    expm1_f64(f64::from(x)) as f32
}

/// Cross-ISA deterministic `ln(x)` for `f32` (`<= 1 ULP`, bit-identical with `broomstick-simd::elem`).
#[inline]
#[must_use]
pub fn ln_f32(x: f32) -> f32 {
    if (f32::MIN_POSITIVE..=f32::MAX).contains(&x) {
        ln_core_f32(x)
    } else {
        ln_f64(f64::from(x)) as f32
    }
}

/// Cross-ISA deterministic `ln(1 + x)` for `f32` (`<= 1 ULP`, bit-identical with `broomstick-simd::elem`).
#[inline]
#[must_use]
pub fn ln_1p_f32(x: f32) -> f32 {
    if x > -1.0 && x <= 1.0e37 {
        ln_1p_core_f32(x)
    } else {
        ln_1p_f64(f64::from(x)) as f32
    }
}

/// Cross-ISA deterministic `(sin(x), cos(x))` for `f32` (`<= 1 ULP`, bit-identical with `broomstick-simd::elem`).
#[inline]
#[must_use]
pub fn sin_cos_f32(x: f32) -> (f32, f32) {
    if x.abs() <= TRIG_LIMIT_F32 {
        let k = round_nearest_f32(x * FRAC_2_PI_F32);
        let nk = -k;
        let r = if k == 0.0 {
            x
        } else {
            fma_f32(
                nk,
                PIO2_3_F32,
                fma_f32(nk, PIO2_2_F32, fma_f32(nk, PIO2_1_F32, x)),
            )
        };

        let r2 = r * r;
        let r4 = r2 * r2;

        let s01 = fma_f32(r2, 1.0 / 120.0, -1.0 / 6.0);
        let s23 = fma_f32(r2, 1.0 / 362_880.0, -1.0 / 5_040.0);
        let s = fma_f32(r * r2, fma_f32(r4, s23, s01), r);

        let c01 = fma_f32(r2, -1.0 / 720.0, 1.0 / 24.0);
        let c2 = 1.0 / 40_320.0;
        let c = fma_f32(r4, fma_f32(r4, c2, c01), fma_f32(r2, -0.5, 1.0));

        let q = (k as i32) & 3;
        let (sin_raw, cos_v) = match q {
            0 => (s, c),
            1 => (c, -s),
            2 => (-s, -c),
            _ => (-c, s),
        };
        let sin_v = if x == 0.0 { x } else { sin_raw };

        return (sin_v, cos_v);
    }

    let (s, c) = sin_cos_f64(f64::from(x));
    (s as f32, c as f32)
}

/// Cross-ISA deterministic `sin(x)` for `f32`.
#[inline]
#[must_use]
pub fn sin_f32(x: f32) -> f32 {
    sin_cos_f32(x).0
}

/// Cross-ISA deterministic `cos(x)` for `f32`.
#[inline]
#[must_use]
pub fn cos_f32(x: f32) -> f32 {
    sin_cos_f32(x).1
}

/// Cross-ISA deterministic `tanh(x)` for `f32` (`<= 1 ULP`, bit-identical with `broomstick-simd::elem`).
#[inline]
#[must_use]
pub fn tanh_f32(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }

    let ax = x.abs();

    if ax >= 10.0 {
        return 1.0_f32.copysign(x);
    }

    if ax <= 0.6 {
        let z = ax * ax;
        let p = fma_f32(z, -2.0 / 135.0, -1.0 / 3.0);
        let q = fma_f32(z, fma_f32(z, 1.0 / 63.0, 4.0 / 9.0), 1.0);
        let mag = fma_f32(ax * z, p / q, ax);

        return mag.copysign(x);
    }

    let e = exp_core_f32(2.0 * ax);
    (1.0 - 2.0 / (e + 1.0)).copysign(x)
}

/// Cross-ISA deterministic `sqrt(x)` for `f32` (correctly rounded IEEE-754 `0.5 ULP`).
#[inline]
#[must_use]
pub fn sqrt_f32(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }

    #[cfg(not(feature = "std"))]
    {
        no_std_math::f32_sqrt(x)
    }
}

/// Cross-ISA deterministic `1 / sqrt(x)` for `f32` (`<= 1 ULP`, bit-identical with `broomstick-simd::elem`).
#[inline]
#[must_use]
pub fn recip_sqrt_f32(x: f32) -> f32 {
    let s = sqrt_f32(x);
    let r = 1.0 / s;

    if x > 0.0 && x < 1.0e37 {
        let err_div = fma_f32(-s, r, 1.0);
        let err_sq = fma_f32(-s, s, x);
        let corr = fma_f32(-0.5 * r, err_sq * r, err_div);
        fma_f32(r, corr, r)
    } else {
        r
    }
}

/// Cross-ISA deterministic `limexp(x, x_max)` for `f32` (`<= 1 ULP`, bit-identical with `broomstick-simd::elem`).
#[inline]
#[must_use]
pub fn limexp_f32(x: f32, x_max: f32) -> f32 {
    if !x_max.is_finite()
        || x_max.abs() > EXP_LIMIT_F32
        || !(-EXP_LIMIT_F32..=f32::MAX).contains(&x)
    {
        return limexp_f64(f64::from(x), f64::from(x_max)) as f32;
    }

    if x <= x_max {
        exp_core_f32(x)
    } else {
        let em = exp_f32(x_max);
        let d = x - x_max;
        let frac = d / (1.0 + d);
        em * fma_f32(0.5 * d, frac, 1.0 + d)
    }
}

/// Cross-ISA deterministic `softplus(x)` for `f32` (`<= 1 ULP`, bit-identical with `broomstick-simd::elem`).
#[inline]
#[must_use]
pub fn softplus_f32(x: f32) -> f32 {
    let ax = x.abs();

    if ax <= EXP_LIMIT_F32 {
        let e = exp_core_f32(-ax);
        let ln_term = ln_1p_core_f32(e);
        let max_x_0 = if x > 0.0 { x } else { 0.0 };

        max_x_0 + ln_term
    } else {
        softplus_f64(f64::from(x)) as f32
    }
}

/// Cross-ISA deterministic `pow(x, y)` for `f32` (`<= 1 ULP`).
#[inline]
#[must_use]
pub fn pow_f32(x: f32, y: f32) -> f32 {
    no_std_math::f32_powf(x, y)
}

/// Cross-ISA deterministic `atan2(y, x)` for `f32` (`<= 1 ULP`).
#[inline]
#[must_use]
pub fn atan2_f32(y: f32, x: f32) -> f32 {
    no_std_math::f32_atan2(y, x)
}

// ============================================================================
// Generic Facade Over f64 & f32
// ============================================================================

mod sealed {
    pub trait Sealed {}
    impl Sealed for f64 {}
    impl Sealed for f32 {}
}

/// Floating-point scalar supported by the cross-ISA deterministic math facade
/// (`f64` and `f32`).
pub trait DeterministicFloat: sealed::Sealed + Copy {
    /// Deterministic `exp(self)`.
    fn det_exp(self) -> Self;
    /// Deterministic `exp(self) - 1`.
    fn det_expm1(self) -> Self;
    /// Deterministic `ln(self)`.
    fn det_ln(self) -> Self;
    /// Deterministic `ln(1 + self)`.
    fn det_ln_1p(self) -> Self;
    /// Deterministic `(sin(self), cos(self))`.
    fn det_sin_cos(self) -> (Self, Self);
    /// Deterministic `tanh(self)`.
    fn det_tanh(self) -> Self;
    /// Deterministic `self.powf(exponent)`.
    fn det_pow(self, exponent: Self) -> Self;
    /// Deterministic `atan2(self, x)`.
    fn det_atan2(self, x: Self) -> Self;
    /// Deterministic `sqrt(self)`.
    fn det_sqrt(self) -> Self;
    /// Deterministic `1 / sqrt(self)`.
    fn det_recip_sqrt(self) -> Self;
    /// Deterministic compact-model `limexp(self, x_max)`.
    fn det_limexp(self, x_max: Self) -> Self;
    /// Deterministic `softplus(self)`.
    fn det_softplus(self) -> Self;
}

impl DeterministicFloat for f64 {
    #[inline]
    fn det_exp(self) -> Self {
        exp_f64(self)
    }

    #[inline]
    fn det_expm1(self) -> Self {
        expm1_f64(self)
    }

    #[inline]
    fn det_ln(self) -> Self {
        ln_f64(self)
    }

    #[inline]
    fn det_ln_1p(self) -> Self {
        ln_1p_f64(self)
    }

    #[inline]
    fn det_sin_cos(self) -> (Self, Self) {
        sin_cos_f64(self)
    }

    #[inline]
    fn det_tanh(self) -> Self {
        tanh_f64(self)
    }

    #[inline]
    fn det_pow(self, exponent: Self) -> Self {
        pow_f64(self, exponent)
    }

    #[inline]
    fn det_atan2(self, x: Self) -> Self {
        atan2_f64(self, x)
    }

    #[inline]
    fn det_sqrt(self) -> Self {
        sqrt_f64(self)
    }

    #[inline]
    fn det_recip_sqrt(self) -> Self {
        recip_sqrt_f64(self)
    }

    #[inline]
    fn det_limexp(self, x_max: Self) -> Self {
        limexp_f64(self, x_max)
    }

    #[inline]
    fn det_softplus(self) -> Self {
        softplus_f64(self)
    }
}

impl DeterministicFloat for f32 {
    #[inline]
    fn det_exp(self) -> Self {
        exp_f32(self)
    }

    #[inline]
    fn det_expm1(self) -> Self {
        expm1_f32(self)
    }

    #[inline]
    fn det_ln(self) -> Self {
        ln_f32(self)
    }

    #[inline]
    fn det_ln_1p(self) -> Self {
        ln_1p_f32(self)
    }

    #[inline]
    fn det_sin_cos(self) -> (Self, Self) {
        sin_cos_f32(self)
    }

    #[inline]
    fn det_tanh(self) -> Self {
        tanh_f32(self)
    }

    #[inline]
    fn det_pow(self, exponent: Self) -> Self {
        pow_f32(self, exponent)
    }

    #[inline]
    fn det_atan2(self, x: Self) -> Self {
        atan2_f32(self, x)
    }

    #[inline]
    fn det_sqrt(self) -> Self {
        sqrt_f32(self)
    }

    #[inline]
    fn det_recip_sqrt(self) -> Self {
        recip_sqrt_f32(self)
    }

    #[inline]
    fn det_limexp(self, x_max: Self) -> Self {
        limexp_f32(self, x_max)
    }

    #[inline]
    fn det_softplus(self) -> Self {
        softplus_f32(self)
    }
}

/// Cross-ISA deterministic `exp(x)` (`<= 1 ULP`).
#[inline]
#[must_use]
pub fn exp<F: DeterministicFloat>(x: F) -> F {
    x.det_exp()
}

/// Cross-ISA deterministic `exp(x) - 1` (`<= 1 ULP`).
#[inline]
#[must_use]
pub fn expm1<F: DeterministicFloat>(x: F) -> F {
    x.det_expm1()
}

/// Cross-ISA deterministic `ln(x)` (`<= 1 ULP`).
#[inline]
#[must_use]
pub fn ln<F: DeterministicFloat>(x: F) -> F {
    x.det_ln()
}

/// Cross-ISA deterministic `ln(1 + x)` (`<= 1 ULP`).
#[inline]
#[must_use]
pub fn ln_1p<F: DeterministicFloat>(x: F) -> F {
    x.det_ln_1p()
}

/// Cross-ISA deterministic `(sin(x), cos(x))` (`<= 1 ULP`).
#[inline]
#[must_use]
pub fn sin_cos<F: DeterministicFloat>(x: F) -> (F, F) {
    x.det_sin_cos()
}

/// Cross-ISA deterministic `sin(x)` (`<= 1 ULP`).
#[inline]
#[must_use]
pub fn sin<F: DeterministicFloat>(x: F) -> F {
    x.det_sin_cos().0
}

/// Cross-ISA deterministic `cos(x)` (`<= 1 ULP`).
#[inline]
#[must_use]
pub fn cos<F: DeterministicFloat>(x: F) -> F {
    x.det_sin_cos().1
}

/// Cross-ISA deterministic `tanh(x)` (`<= 1 ULP`).
#[inline]
#[must_use]
pub fn tanh<F: DeterministicFloat>(x: F) -> F {
    x.det_tanh()
}

/// Cross-ISA deterministic `pow(x, y)` (`<= 1 ULP`).
#[inline]
#[must_use]
pub fn pow<F: DeterministicFloat>(x: F, y: F) -> F {
    x.det_pow(y)
}

/// Cross-ISA deterministic `atan2(y, x)` (`<= 1 ULP`).
#[inline]
#[must_use]
pub fn atan2<F: DeterministicFloat>(y: F, x: F) -> F {
    y.det_atan2(x)
}

/// Cross-ISA deterministic `sqrt(x)` (correctly rounded `0.5 ULP`).
#[inline]
#[must_use]
pub fn sqrt<F: DeterministicFloat>(x: F) -> F {
    x.det_sqrt()
}

/// Cross-ISA deterministic `1 / sqrt(x)` (`<= 1 ULP`).
#[inline]
#[must_use]
pub fn recip_sqrt<F: DeterministicFloat>(x: F) -> F {
    x.det_recip_sqrt()
}

/// Cross-ISA deterministic compact-model `limexp(x, x_max)` (`<= 1 ULP`).
#[inline]
#[must_use]
pub fn limexp<F: DeterministicFloat>(x: F, x_max: F) -> F {
    x.det_limexp(x_max)
}

/// Cross-ISA deterministic `softplus(x)` (`<= 1 ULP`).
#[inline]
#[must_use]
pub fn softplus<F: DeterministicFloat>(x: F) -> F {
    x.det_softplus()
}

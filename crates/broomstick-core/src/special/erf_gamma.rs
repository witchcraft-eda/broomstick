//! Special mathematical functions (`erf`, `erfc`, `erfinv`, `erfcinv`, `lgamma`,
//! `tgamma`, `ln_beta`, `normal_cdf`, `normal_inv_cdf`).
//!
//! All routines are `#![no_std]`, zero-allocation, and `#![forbid(unsafe_code)]`,
//! engineered to avoid subtractive cancellation and premature underflow across
//! the full floating-point domain.

use crate::compensated::{DD_LN_2, DD_PI, DoubleDouble, two_prod};
use crate::scaled::{decompose, scale_pow2};
use crate::{Elementary, Float, One};

/// Exact 106-bit `sqrt(2)`.
const DD_SQRT_2: DoubleDouble =
    DoubleDouble::new(core::f64::consts::SQRT_2, -9.667_293_313_452_913e-17);

/// Exact 106-bit `1 / sqrt(2)`.
const DD_FRAC_1_SQRT_2: DoubleDouble =
    DoubleDouble::new(core::f64::consts::FRAC_1_SQRT_2, -4.833_646_656_726_457e-17);

/// Exact 106-bit `2 / sqrt(π)`.
const DD_FRAC_2_SQRT_PI: DoubleDouble =
    DoubleDouble::new(core::f64::consts::FRAC_2_SQRT_PI, 1.533_545_961_316_588e-17);

/// Exact 106-bit `sqrt(π) / 2`.
const DD_SQRT_PI_HALF: DoubleDouble =
    DoubleDouble::new(0.886_226_925_452_758, -3.833_293_249_912_899_3e-17);

/// Exact 106-bit `0.5 * ln(2π)`.
const DD_HALF_LN_2PI: DoubleDouble =
    DoubleDouble::new(0.918_938_533_204_672_8, -3.878_294_158_067_241_4e-17);

/// Exact 106-bit `ln(π)`.
const DD_LN_PI: DoubleDouble =
    DoubleDouble::new(1.144_729_885_849_400_2, 1.026_595_116_270_782_6e-17);

/// Exact 106-bit Euler–Mascheroni constant `γ`.
#[allow(clippy::approx_constant)]
pub(super) const DD_EULER_GAMMA: DoubleDouble =
    DoubleDouble::new(0.577_215_664_901_532_9, -4.942_914_575_377_215e-18);

/// Exact `1 / sqrt(π)`.
const FRAC_1_SQRT_PI: f64 = 0.564_189_583_547_756_3;

/// Exact `sqrt(2 / π)`.
const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;

/// Exact `sqrt(2π)`.
const SQRT_TAU: f64 = 2.506_628_274_631_000_7;

/// Exact `sqrt(π)`.
const SQRT_PI: f64 = 1.772_453_850_905_516;

/// `ζ(k) / k` for `k = 2..=9` used for `lgamma(1 + u)` near `u = 0`.
const ZETA_OVER_K: [DoubleDouble; 8] = [
    DoubleDouble::new(0.822_467_033_424_113_2, 1.520_336_175_199_238e-17),
    DoubleDouble::new(0.400_685_634_386_531_43, -2.250_747_042_487_504e-18),
    DoubleDouble::new(0.270_580_808_427_784_54, 1.187_128_010_713_841_2e-17),
    DoubleDouble::new(0.207_385_551_028_673_98, 4.099_767_328_621_813e-18),
    DoubleDouble::new(0.169_557_176_997_408_2, 2.239_385_133_016_723_8e-18),
    DoubleDouble::new(0.144_049_896_768_846_1, 9.623_140_085_232_555e-18),
    DoubleDouble::new(0.125_509_669_524_743_04, -2.521_468_538_467_230_5e-18),
    DoubleDouble::new(0.111_334_265_869_564_69, 4.643_990_572_582_924e-18),
];

/// Stirling Bernoulli coefficients `B_{2k} / (2k * (2k - 1))` for `k = 1..=10`.
const STIRLING_COEFFS: [DoubleDouble; 10] = [
    DoubleDouble::new(0.083_333_333_333_333_33, 4.625_929_269_271_485e-18),
    DoubleDouble::new(-0.002_777_777_777_777_778, 1.060_108_790_874_715_4e-19),
    DoubleDouble::new(0.000_793_650_793_650_793_7, 6.883_823_317_368_282e-22),
    DoubleDouble::new(-0.000_595_238_095_238_095_3, 5.369_382_187_547_26e-20),
    DoubleDouble::new(0.000_841_750_841_750_841_7, 3.687_017_488_923_769_4e-20),
    DoubleDouble::new(-0.001_917_526_917_526_917_6, 1.067_570_277_687_247_5e-19),
    DoubleDouble::new(0.006_410_256_410_256_41, 2.224_004_456_380_521_7e-19),
    DoubleDouble::new(-0.029_550_653_594_771_242, 4.861_760_957_508_855e-19),
    DoubleDouble::new(0.179_644_372_368_830_57, -6.401_600_482_710_946e-19),
    DoubleDouble::new(-1.392_432_216_905_901_1, 1.583_705_698_923_030_3e-17),
];

/// Exact factorials `n!` for `n = 0..=22` (all exact in IEEE-754 `f64`).
const EXACT_FACTORIAL: [f64; 23] = [
    1.0,
    1.0,
    2.0,
    6.0,
    24.0,
    120.0,
    720.0,
    5_040.0,
    40_320.0,
    362_880.0,
    3_628_800.0,
    39_916_800.0,
    479_001_600.0,
    6_227_020_800.0,
    87_178_291_200.0,
    1_307_674_368_000.0,
    20_922_789_888_000.0,
    355_687_428_096_000.0,
    6_402_373_705_728_000.0,
    121_645_100_408_832_000.0,
    2_432_902_008_176_640_000.0,
    51_090_942_171_709_440_000.0,
    1_124_000_727_777_607_680_000.0,
];

/// Chebyshev expansion of `erf(x) / x` as a function of `u = x^2 ∈ [0, 1]`,
/// mapped linearly to `s = 2*x^2 - 1 ∈ [-1, 1]`. Truncation error `< 3e-23`.
const ERF_OVER_X_CHEB: [f64; 16] = [
    0.975_476_939_382_654_1,
    -0.142_261_205_103_713_65,
    0.010_035_582_187_599_796,
    -0.000_576_876_469_976_748_5,
    2.741_993_125_219_606e-5,
    -1.104_317_550_734_450_7e-6,
    3.848_875_542_034_503_6e-8,
    -1.180_858_253_387_546_6e-9,
    3.233_421_582_605_090_7e-11,
    -7.991_015_947_004_549e-13,
    1.799_072_511_396_145_6e-14,
    -3.718_635_487_818_693e-16,
    7.103_599_003_714_241e-18,
    -1.261_245_511_904_733_6e-19,
    2.091_640_607_626_814_7e-21,
    -3.253_313_301_723_579e-23,
];

/// Chebyshev expansion of `erfcx(x)` for `x ∈ [1, 4]` via `s = (13 - 7*x) / (3*(x + 1))`.
/// Truncation error `< 8e-20`.
const ERFCX_1_TO_4_CHEB: [f64; 20] = [
    0.276_936_628_192_484_1,
    0.145_623_308_405_309_52,
    0.005_369_377_902_851_285,
    -0.000_333_811_667_126_654_37,
    -1.442_871_255_122_863e-5,
    2.578_645_134_599_053_3e-6,
    -6.251_457_060_728_377e-8,
    -1.607_144_048_012_090_3e-8,
    2.038_765_765_221_305e-9,
    -4.905_271_399_782_260_6e-11,
    -1.641_483_608_413_774_7e-11,
    2.563_106_695_177_936_6e-12,
    -1.341_404_164_444_152_5e-13,
    -1.418_995_399_553_429_7e-14,
    3.829_708_057_395_939_4e-15,
    -3.807_855_280_330_825_6e-16,
    4.835_331_454_455_204e-18,
    4.831_507_371_356_017_4e-18,
    -8.799_181_176_644_121e-19,
    7.709_399_462_909_23e-20,
];

/// Chebyshev expansion of `x * sqrt(π) * erfcx(x)` for `x ∈ [4, 12]` via `s = (12 - 2*x) / x`.
/// Truncation error `< 2e-20`.
const X_SQRT_PI_ERFCX_4_TO_12_CHEB: [f64; 18] = [
    0.985_291_218_590_980_3,
    -0.012_682_645_460_201_826,
    -0.001_360_509_251_558_953,
    5.161_125_378_634_681e-5,
    1.385_724_654_227_656e-6,
    -2.007_185_808_577_110_4e-7,
    4.282_288_756_214_035e-9,
    5.895_111_974_080_313e-10,
    -5.346_485_282_655_91e-11,
    3.619_134_515_323_431_4e-13,
    2.744_245_397_526_136_5e-13,
    -2.232_034_790_193_911_8e-14,
    -4.603_002_093_499_329e-17,
    1.590_982_841_112_235_7e-16,
    -1.351_399_916_605_128_4e-17,
    -4.256_579_676_539_582e-21,
    1.107_938_931_252_270_8e-19,
    -1.103_432_954_413_646_4e-20,
];

/// Evaluate `ERF_OVER_X_CHEB` on `[-1, 1]` using hybrid `f64`/`DoubleDouble`
/// Clenshaw recurrence: terms `k >= 4` have `|c_k| < 3e-5` so plain `f64` FMA
/// yields > 65 bits of precision, while the final 4 terms use `DoubleDouble`.
#[inline]
fn cheb_erf_unit_dd(s: DoubleDouble) -> DoubleDouble {
    let sf = s.rounded();
    let two_sf = sf + sf;
    let mut b1f = 0.0_f64;
    let mut b2f = 0.0_f64;

    for &c in ERF_OVER_X_CHEB[4..].iter().rev() {
        let b0f = crate::Arithmetic::mul_add(two_sf, b1f, c - b2f);
        b2f = b1f;
        b1f = b0f;
    }

    let two_s = s.shifted(1);
    let mut b1 = DoubleDouble::from(b1f);
    let mut b2 = DoubleDouble::from(b2f);

    for &c in ERF_OVER_X_CHEB[1..4].iter().rev() {
        let b0 = two_s * b1 - b2 + DoubleDouble::from(c);

        b2 = b1;
        b1 = b0;
    }

    s * b1 - b2 + DoubleDouble::from(ERF_OVER_X_CHEB[0])
}

/// Hybrid FMA/compensated Clenshaw evaluation for well-conditioned rapidly
/// decaying Chebyshev expansions (`erfcx` on `[1, 4]` and `[4, 12]`): evaluates
/// trailing terms `k >= 3` (`|c_k| < 4e-4`) in plain `f64` FMA and the final 3
/// terms with error-free compensation, preserving `<= 1 ULP` accuracy.
#[inline]
fn cheb_hybrid_f64(coeffs: &[f64], s: f64) -> f64 {
    let two_s = s + s;
    let mut b1 = 0.0_f64;
    let mut b2 = 0.0_f64;

    for &c in coeffs[3..].iter().rev() {
        let b0 = crate::Arithmetic::mul_add(two_s, b1, c - b2);
        b2 = b1;
        b1 = b0;
    }

    let mut e1 = 0.0_f64;
    let mut e2 = 0.0_f64;

    for &ck in coeffs[1..3].iter().rev() {
        let (p, pi) = two_prod(two_s, b1);
        let (s1, e_s1) = crate::compensated::two_sum(p, -b2);
        let (b0, e_s2) = crate::compensated::two_sum(s1, ck);
        let e0 = crate::Arithmetic::mul_add(two_s, e1, ((pi + e_s1) + e_s2) - e2);

        b2 = b1;
        e2 = e1;
        b1 = b0;
        e1 = e0;
    }

    let (p, pi) = two_prod(s, b1);
    let (s1, e_s1) = crate::compensated::two_sum(p, -b2);
    let (s2, e_s2) = crate::compensated::two_sum(s1, coeffs[0]);
    let err = crate::Arithmetic::mul_add(s, e1, ((pi + e_s1) + e_s2) - e2);

    s2 + err
}

/// Evaluate `erf(x)` for `0 <= x <= 1` with ~60+ bits of accuracy (returning a `DoubleDouble`)
/// so `1 - erf(x)` loses no precision near `x = 1`.
fn erf_unit_dd(x: f64) -> DoubleDouble {
    let xd = DoubleDouble::from(x);
    let s = (xd * xd).shifted(1) - DoubleDouble::ONE;

    xd * cheb_erf_unit_dd(s)
}

/// Evaluate `erfcx(x) = exp(x^2) * erfc(x)` for `x >= 0`.
fn erfcx_nonneg_f64(x: f64) -> f64 {
    if x < 1.0 {
        let xd = DoubleDouble::from(x);
        let erfc_dd = DoubleDouble::ONE - erf_unit_dd(x);

        return ((xd * xd).exp() * erfc_dd).rounded();
    }

    if x <= 4.0 {
        let s = (13.0 - 7.0 * x) / (3.0 * (x + 1.0));

        return cheb_hybrid_f64(&ERFCX_1_TO_4_CHEB, s);
    }

    if x <= 12.0 {
        let s = (12.0 - 2.0 * x) / x;
        let scaled = cheb_hybrid_f64(&X_SQRT_PI_ERFCX_4_TO_12_CHEB, s);

        return scaled / (x * SQRT_PI);
    }

    if x >= 1.0e154 {
        return FRAC_1_SQRT_PI / x;
    }

    // 10-step Laplace continued fraction gives < 3e-20 relative error for x >= 12.
    let mut f = x;

    for k in (1..=10).rev() {
        f = x + (0.5 * f64::from(k)) / f;
    }

    FRAC_1_SQRT_PI / f
}

/// Evaluate `exp(-x^2) * scale` for `x >= 1` using exact `two_prod(x, x)` splitting
/// and half-exponent squaring to eliminate rounding amplification and subnormal loss.
fn exp_neg_sq_times(x: f64, scale: f64) -> f64 {
    let (x2_hi, x2_lo) = two_prod(x, x);
    let e_half = Elementary::exp(-0.5 * x2_hi);
    // |x2_lo| <= 0.5 * ulp(x^2) < 1e-13 for x <= 27.3, so exp(-x2_lo) = 1 - x2_lo to > 80 bits.
    let e_lo = 1.0 - x2_lo;

    ((e_half * scale) * e_lo) * e_half
}

fn erf_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }

    if x == 0.0 {
        return x;
    }

    let ax = x.abs();

    let mag = if ax < 1.0e-10 {
        (DoubleDouble::from(ax) * DD_FRAC_2_SQRT_PI).rounded()
    } else if ax <= 1.0 {
        erf_unit_dd(ax).rounded()
    } else if ax < 6.0 {
        1.0 - exp_neg_sq_times(ax, erfcx_nonneg_f64(ax))
    } else {
        1.0
    };

    mag.copysign(x)
}

fn erfc_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }

    if x == 0.0 {
        return 1.0;
    }

    if x < 0.0 {
        let ax = -x;

        if ax <= 1.0 {
            return (DoubleDouble::ONE + erf_unit_dd(ax)).rounded();
        }

        if ax < 6.0 {
            return 2.0 - exp_neg_sq_times(ax, erfcx_nonneg_f64(ax));
        }

        return 2.0;
    }

    if x <= 1.0 {
        return (DoubleDouble::ONE - erf_unit_dd(x)).rounded();
    }

    if x > 27.3 {
        return 0.0;
    }

    exp_neg_sq_times(x, erfcx_nonneg_f64(x))
}

fn erfcx_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }

    if x.is_infinite() {
        return if x.is_sign_positive() {
            0.0
        } else {
            f64::INFINITY
        };
    }

    if x >= 0.0 {
        return erfcx_nonneg_f64(x);
    }

    let ax = -x;

    if ax > 26.64 {
        return f64::INFINITY;
    }

    let xd = DoubleDouble::from(ax);
    let exp_x2 = (xd * xd).exp();

    (exp_x2.shifted(1) - DoubleDouble::from(erfcx_nonneg_f64(ax))).rounded()
}

/// Solve `erf(x) = y` for `0 < y <= 0.75` to `< 1 ULP`.
fn erfinv_central(y: f64) -> f64 {
    const A: f64 = 0.147;

    if y < 1.0e-8 {
        let s = DoubleDouble::from(y) * DD_SQRT_PI_HALF;
        let s2 = s * s;

        return (s * (DoubleDouble::ONE + s2 / DoubleDouble::from(3.0))).rounded();
    }

    // Winitzki initial approximation (relative error < 4e-4 on (0, 0.75]).
    let l = Elementary::ln(1.0 - y * y);
    let t = 2.0 / (core::f64::consts::PI * A) + 0.5 * l;
    let mut x = Elementary::sqrt((Elementary::sqrt(t * t - l / A) - t).max(0.0));

    // Three Halley iterations (cubic convergence from ~3.5 digits -> full 53 bits).
    for _ in 0..3 {
        let err = erf_unit_dd(x) - DoubleDouble::from(y);
        let err_f = err.rounded();

        if err_f == 0.0 {
            break;
        }

        let deriv = core::f64::consts::FRAC_2_SQRT_PI * Elementary::exp(-x * x);
        let u = err_f / deriv;
        let step = u / (1.0 + x * u);

        x -= step;

        if step.abs() <= 0.5 * f64::EPSILON * x.abs() {
            break;
        }
    }

    x
}

/// Solve `erfc(x) = p` for `0 < p <= 0.25` (including subnormal `p` down to `5e-324`)
/// using log-space Halley refinement in `DoubleDouble` to eliminate cancellation.
fn erfcinv_tail(p: f64) -> f64 {
    let (m, e) = decompose(p);
    let ln_p = DoubleDouble::from(m).ln() + DoubleDouble::from(f64::from(e)) * DD_LN_2;
    let t = (-ln_p).rounded();

    // Two-step asymptotic initializer accurate to ~1% across the full tail.
    let x1 = Elementary::sqrt((t - 0.5 * Elementary::ln(core::f64::consts::PI * t)).max(0.25));
    let mut x =
        Elementary::sqrt((t - Elementary::ln(SQRT_PI * x1 * (1.0 + 0.5 / (x1 * x1)))).max(0.25));

    // Log-space Halley on g(x) = ln(erfcx(x)) - x^2 - ln(p) = 0.
    for _ in 0..5 {
        let ex = erfcx_nonneg_f64(x);
        let xd = DoubleDouble::from(x);
        let g = (DoubleDouble::from(ex).ln() - xd * xd - ln_p).rounded();
        let gp = -core::f64::consts::FRAC_2_SQRT_PI / ex;
        let u = g / gp;
        let step = u / (1.0 + u * (x + 0.5 * gp));

        x -= step;

        if step.abs() <= 0.5 * f64::EPSILON * x.abs() {
            break;
        }
    }

    x
}

fn erfinv_f64(y: f64) -> f64 {
    if y.is_nan() || !(-1.0..=1.0).contains(&y) {
        return f64::NAN;
    }

    if y == 0.0 {
        return y;
    }

    let ay = y.abs();

    if ay == 1.0 {
        return f64::INFINITY.copysign(y);
    }

    let mag = if ay <= 0.75 {
        erfinv_central(ay)
    } else {
        // 1.0 - ay is exact by Sterbenz's lemma for ay >= 0.5.
        erfcinv_tail(1.0 - ay)
    };

    mag.copysign(y)
}

fn erfcinv_f64(p: f64) -> f64 {
    if p.is_nan() || !(0.0..=2.0).contains(&p) {
        return f64::NAN;
    }

    if p == 0.0 {
        return f64::INFINITY;
    }

    if p == 2.0 {
        return f64::NEG_INFINITY;
    }

    if p == 1.0 {
        return 0.0;
    }

    if p <= 0.25 {
        erfcinv_tail(p)
    } else if p <= 1.75 {
        // 1.0 - p is exact by Sterbenz's lemma on [0.5, 2.0].
        erfinv_f64(1.0 - p)
    } else {
        // 2.0 - p is exact by Sterbenz's lemma on [1.0, 2.0].
        -erfcinv_tail(2.0 - p)
    }
}

/// Evaluate the Stirling remainder `Δ(x) = sum_{k=1}^{10} B_{2k}/(2k(2k-1) x^{2k-1})`
/// for `x >= 12` to ~100 bits.
fn stirling_correction_dd(x: DoubleDouble) -> DoubleDouble {
    let inv_x = DoubleDouble::ONE / x;
    let inv_x2 = inv_x * inv_x;
    let mut sum = STIRLING_COEFFS[STIRLING_COEFFS.len() - 1];

    for &c in STIRLING_COEFFS[..STIRLING_COEFFS.len() - 1].iter().rev() {
        sum = sum * inv_x2 + c;
    }

    sum * inv_x
}

/// Compute `ln(Γ(x))` for `x > 0` in `DoubleDouble` precision (~65–100 bits).
pub(super) fn lgamma_pos_dd(x: f64) -> DoubleDouble {
    // Near x = 1 and x = 2, ln(Γ(x)) has simple zeros; use the direct Taylor
    // expansion around x = 1 (truncation error < 1e-25 for |u| <= 0.004).
    if (x - 1.0).abs() <= 0.004 {
        let u = DoubleDouble::from(x - 1.0);
        let mut poly = ZETA_OVER_K[ZETA_OVER_K.len() - 1];

        for &zk in ZETA_OVER_K[..ZETA_OVER_K.len() - 1].iter().rev() {
            poly = zk + u * (-poly);
        }

        return u * (-DD_EULER_GAMMA + u * poly);
    }

    if (x - 2.0).abs() <= 0.004 {
        // ln Γ(2 + u) = ln(1 + u) + ln Γ(1 + u).
        let u = DoubleDouble::from(x - 2.0);
        let mut poly = ZETA_OVER_K[ZETA_OVER_K.len() - 1];

        for &zk in ZETA_OVER_K[..ZETA_OVER_K.len() - 1].iter().rev() {
            poly = zk + u * (-poly);
        }

        return u.ln_1p() + u * (-DD_EULER_GAMMA + u * poly);
    }

    // Shift x upward to z >= 12 using Γ(z) = Γ(x) * prod_{k=0}^{n-1} (x + k).
    let mut z = DoubleDouble::from(x);
    let mut prod = DoubleDouble::ONE;

    while z.rounded() < 12.0 {
        prod *= z;
        z += DoubleDouble::ONE;
    }

    let stirling =
        (z - DoubleDouble::from(0.5)) * z.ln() - z + DD_HALF_LN_2PI + stirling_correction_dd(z);

    if prod.is_one() {
        stirling
    } else {
        stirling - prod.ln()
    }
}

/// Compute `sin(π * x)` accurately in `DoubleDouble` by reducing `x` mod 2 first.
pub(super) fn sin_pi_dd(x: f64) -> DoubleDouble {
    let r = x.abs() % 2.0;
    let u = if r > 1.0 { 2.0 - r } else { r };
    let v = if u > 0.5 { 1.0 - u } else { u };

    let s = if v <= 0.25 {
        (DD_PI * DoubleDouble::from(v)).sin()
    } else {
        (DD_PI * DoubleDouble::from(0.5 - v)).cos()
    };

    let neg = (r > 1.0) ^ x.is_sign_negative();

    if neg { -s } else { s }
}

fn lgamma_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }

    if x.is_infinite() {
        return f64::INFINITY;
    }

    if x == 1.0 || x == 2.0 {
        return 0.0;
    }

    if x <= 0.0 {
        // Poles at zero and all negative integers.
        if x == Float::floor(x) {
            return f64::INFINITY;
        }

        if x < -2.55e305 {
            return f64::INFINITY;
        }

        let s_abs = sin_pi_dd(x).abs();
        let lg_reflect = lgamma_pos_dd(1.0 - x);

        return (DD_LN_PI - s_abs.ln() - lg_reflect).rounded();
    }

    if x > 2.55e305 {
        return f64::INFINITY;
    }

    lgamma_pos_dd(x).rounded()
}

fn tgamma_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }

    if x == 0.0 {
        return f64::INFINITY.copysign(x);
    }

    if x.is_infinite() {
        return if x.is_sign_positive() {
            f64::INFINITY
        } else {
            f64::NAN
        };
    }

    if x > 0.0 {
        if x == Float::floor(x) && x <= 23.0 {
            return EXACT_FACTORIAL[(x as usize) - 1];
        }

        if x > 171.624_376_956_302_74 {
            return f64::INFINITY;
        }

        if x < 12.0 {
            // Compute Γ(x) = Γ(z) / prod_{k=0}^{n-1} (x + k) directly for full precision.
            let mut z = DoubleDouble::from(x);
            let mut prod = DoubleDouble::ONE;

            while z.rounded() < 12.0 {
                prod *= z;
                z += DoubleDouble::ONE;
            }

            let lg_z = (z - DoubleDouble::from(0.5)) * z.ln() - z
                + DD_HALF_LN_2PI
                + stirling_correction_dd(z);

            return (lg_z.exp() / prod).rounded();
        }

        return lgamma_pos_dd(x).exp().rounded();
    }

    // Negative x: poles at negative integers return NaN per C99 / IEEE.
    if x == Float::floor(x) {
        return f64::NAN;
    }

    let s = sin_pi_dd(x);
    let sign = if s.rounded().is_sign_negative() {
        -1.0_f64
    } else {
        1.0_f64
    };

    if x < -184.0 {
        return 0.0_f64.copysign(sign);
    }

    // Use log-space reflection so subnormal outputs in (-178, -171) do not underflow early.
    let log_mag = DD_LN_PI - s.abs().ln() - lgamma_pos_dd(1.0 - x);
    let mag = log_mag.exp().rounded();

    mag.copysign(sign)
}

pub(super) fn ln_beta_dd(a: f64, b: f64) -> DoubleDouble {
    let (p, q) = if a <= b { (a, b) } else { (b, a) };

    if p < 12.0 && q < 12.0 {
        return lgamma_pos_dd(p) + lgamma_pos_dd(q) - lgamma_pos_dd(p + q);
    }

    let pd = DoubleDouble::from(p);
    let qd = DoubleDouble::from(q);

    if p < 12.0 {
        // q >= 12, p < 12: avoid overflow and cancellation in lgamma(q) - lgamma(p + q).
        let u = pd / qd;
        let ln_q_over_pq = -u.ln_1p();
        let sum_pq = pd + qd;
        let ln_pq = qd.ln() + u.ln_1p();
        let delta_diff = stirling_correction_dd(qd) - stirling_correction_dd(sum_pq);

        return lgamma_pos_dd(p) + (qd - DoubleDouble::from(0.5)) * ln_q_over_pq - pd * ln_pq
            + pd
            + delta_diff;
    }

    // Both p >= 12 and q >= 12: scale by q so p + q cannot overflow even near f64::MAX.
    let r = pd / qd;
    let one_plus_r = DoubleDouble::ONE + r;
    let ln_p_over_pq = (r / one_plus_r).ln();
    let ln_q_over_pq = -r.ln_1p();
    let ln_pq = qd.ln() + r.ln_1p();

    // For very large q, p + q may overflow f64; Stirling correction is O(1/q) so
    // scale down before computing Δ(p + q).
    let delta_pq = if p + q < f64::INFINITY {
        stirling_correction_dd(pd + qd)
    } else {
        let half_pq = pd.halved() + qd.halved();

        stirling_correction_dd(half_pq).halved()
    };

    let delta = stirling_correction_dd(pd) + stirling_correction_dd(qd) - delta_pq;

    (pd - DoubleDouble::from(0.5)) * ln_p_over_pq + (qd - DoubleDouble::from(0.5)) * ln_q_over_pq
        - ln_pq.halved()
        + DD_HALF_LN_2PI
        + delta
}

fn ln_beta_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() || a <= 0.0 || b <= 0.0 {
        return f64::NAN;
    }

    if a.is_infinite() || b.is_infinite() {
        return f64::NEG_INFINITY;
    }

    ln_beta_dd(a, b).rounded()
}

fn normal_cdf_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }

    if x == 0.0 {
        return 0.5;
    }

    if x >= 8.5 {
        return 1.0;
    }

    if x < -38.6 {
        return 0.0;
    }

    let ax = x.abs();

    if ax <= core::f64::consts::SQRT_2 {
        // 2 * (ax / sqrt(2))^2 - 1 = ax^2 - 1 exactly via two_prod(ax, ax).
        let (x2_hi, x2_lo) = two_prod(ax, ax);
        let s = DoubleDouble::new(x2_hi, x2_lo) - DoubleDouble::ONE;
        let z = DoubleDouble::from(ax) * DD_FRAC_1_SQRT_2;
        let erf_z = z * cheb_erf_unit_dd(s);
        let half = DoubleDouble::from(0.5);

        return if x >= 0.0 {
            (half + erf_z.halved()).rounded()
        } else {
            (half - erf_z.halved()).rounded()
        };
    }

    // For |x| > sqrt(2), z = |x| / sqrt(2) > 1 and z^2 = x^2 / 2 is exact via two_prod.
    let z = ax * core::f64::consts::FRAC_1_SQRT_2;
    let ex = erfcx_nonneg_f64(z);
    let (x2_hi, x2_lo) = two_prod(ax, ax);
    let e_quarter = Elementary::exp(-0.25 * x2_hi);
    // |0.5 * x2_lo| < 1e-13 for |x| < 38.6, so exp(-0.5 * x2_lo) = 1 - 0.5 * x2_lo to > 80 bits.
    let e_lo = 1.0 - 0.5 * x2_lo;
    let tail = ((0.5 * e_quarter) * (ex * e_lo)) * e_quarter;

    if x < 0.0 { tail } else { 1.0 - tail }
}

/// Solve `Φ(-z) = p` for `0 < p <= 0.25` directly in log-space (`z > 0`).
fn normal_inv_cdf_tail(p: f64) -> f64 {
    let (m, e) = decompose(p);
    let ln_p = DoubleDouble::from(m).ln() + DoubleDouble::from(f64::from(e)) * DD_LN_2;
    let t = (-ln_p).rounded();

    // Asymptotic initializer: 0.5 * z^2 + ln(z * sqrt(2*pi)) ~ t.
    let two_t = 2.0 * t;
    let z1 = Elementary::sqrt((two_t - Elementary::ln(core::f64::consts::TAU * two_t)).max(0.5));
    let mut z = Elementary::sqrt(
        (two_t - 2.0 * Elementary::ln(SQRT_TAU * z1 * (1.0 + 1.0 / (z1 * z1)))).max(0.5),
    );

    // Log-space Halley on h(z) = ln(0.5 * erfcx(z / sqrt(2))) - 0.5 * z^2 - ln(p) = 0.
    for _ in 0..5 {
        let arg = z * core::f64::consts::FRAC_1_SQRT_2;
        let ex = erfcx_nonneg_f64(arg);
        let zd = DoubleDouble::from(z);
        let h = (DoubleDouble::from(0.5 * ex).ln() - (zd * zd).halved() - ln_p).rounded();
        let hp = -SQRT_2_OVER_PI / ex;
        let u = h / hp;
        let step = u / (1.0 + u * (0.5 * z + 0.5 * hp));

        z -= step;

        if step.abs() <= 0.5 * f64::EPSILON * z.abs() {
            break;
        }
    }

    z
}

fn normal_inv_cdf_f64(p: f64) -> f64 {
    if p.is_nan() || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }

    if p == 0.0 {
        return f64::NEG_INFINITY;
    }

    if p == 1.0 {
        return f64::INFINITY;
    }

    if p == 0.5 {
        return 0.0;
    }

    if p < 0.25 {
        return -normal_inv_cdf_tail(p);
    }

    if p > 0.75 {
        // 1.0 - p is exact by Sterbenz's lemma for p >= 0.5.
        return normal_inv_cdf_tail(1.0 - p);
    }

    // Central regime [0.25, 0.75]: solve erf(x / sqrt(2)) = 2*(p - 0.5).
    // 2*(p - 0.5) is exact in binary floating point on [0.25, 0.75].
    let y = 2.0 * (p - 0.5);
    let ay = y.abs();

    let mag = if ay < 1.0e-8 {
        let s = DoubleDouble::from(ay) * DD_SQRT_PI_HALF;
        let s2 = s * s;

        (DD_SQRT_2 * s * (DoubleDouble::ONE + s2 / DoubleDouble::from(3.0))).rounded()
    } else {
        let u0 = erfinv_central(ay);
        let mut x = (DoubleDouble::from(u0) * DD_SQRT_2).rounded();

        // One final Newton step in DoubleDouble to eliminate sqrt(2) rounding.
        let (x2_hi, x2_lo) = two_prod(x, x);
        let s = DoubleDouble::new(x2_hi, x2_lo) - DoubleDouble::ONE;
        let z = DoubleDouble::from(x) * DD_FRAC_1_SQRT_2;
        let erf_z = z * cheb_erf_unit_dd(s);
        let err = (erf_z - DoubleDouble::from(ay)).rounded();
        let deriv = SQRT_2_OVER_PI * Elementary::exp(-0.5 * x * x);

        x -= err / deriv;
        x
    };

    mag.copysign(y)
}

/// Error function $\operatorname{erf}(x) = \frac{2}{\sqrt{\pi}} \int_0^x e^{-t^2}\,dt$.
#[inline]
#[must_use]
pub fn erf<F: Float>(x: F) -> F {
    F::from_f64(erf_f64(x.to_f64()))
}

/// Complementary error function $\operatorname{erfc}(x) = 1 - \operatorname{erf}(x)$,
/// avoiding catastrophic cancellation for large positive `x`.
#[inline]
#[must_use]
pub fn erfc<F: Float>(x: F) -> F {
    F::from_f64(erfc_f64(x.to_f64()))
}

/// Scaled complementary error function $\operatorname{erfcx}(x) = e^{x^2}\operatorname{erfc}(x)$,
/// remaining finite and well-scaled across large positive `x`.
#[inline]
#[must_use]
pub fn erfcx<F: Float>(x: F) -> F {
    F::from_f64(erfcx_f64(x.to_f64()))
}

/// Inverse error function $\operatorname{erf}^{-1}(y)$ for $y \in [-1, 1]$.
///
/// Returns `±inf` at `±1` and `NaN` outside `[-1, 1]`.
#[inline]
#[must_use]
pub fn erfinv<F: Float>(y: F) -> F {
    F::from_f64(erfinv_f64(y.to_f64()))
}

/// Inverse complementary error function $\operatorname{erfc}^{-1}(p)$ for $p \in [0, 2]$.
///
/// Returns `+inf` at `0`, `0` at `1`, `-inf` at `2`, and `NaN` outside `[0, 2]`.
#[inline]
#[must_use]
pub fn erfcinv<F: Float>(p: F) -> F {
    F::from_f64(erfcinv_f64(p.to_f64()))
}

/// Natural logarithm of the absolute value of the gamma function, $\ln |\Gamma(x)|$.
///
/// Returns `+inf` at zero, negative integers, and `±inf`, and `NaN` for `NaN`.
#[inline]
#[must_use]
pub fn lgamma<F: Float>(x: F) -> F {
    F::from_f64(lgamma_f64(x.to_f64()))
}

/// Gamma function $\Gamma(x)$.
///
/// Matches C99/IEEE conventions: returns `±inf` at `±0`, `NaN` at negative
/// integers and `-inf`, and `+inf` at `+inf`.
#[inline]
#[must_use]
pub fn tgamma<F: Float>(x: F) -> F {
    F::from_f64(tgamma_f64(x.to_f64()))
}

/// Natural logarithm of the Beta function $\ln B(a, b) = \ln \Gamma(a) + \ln \Gamma(b) - \ln \Gamma(a + b)$
/// for $a > 0, b > 0$.
///
/// Avoids intermediate overflow and subtractive cancellation for large arguments.
/// Returns `NaN` when either argument is non-positive or `NaN`, and `-inf` when
/// either argument is `+inf` (and the other is positive).
#[inline]
#[must_use]
pub fn ln_beta<F: Float>(a: F, b: F) -> F {
    F::from_f64(ln_beta_f64(a.to_f64(), b.to_f64()))
}

/// Standard normal cumulative distribution function $\Phi(x) = \frac{1}{2}\operatorname{erfc}(-x / \sqrt{2})$.
#[inline]
#[must_use]
pub fn normal_cdf<F: Float>(x: F) -> F {
    F::from_f64(normal_cdf_f64(x.to_f64()))
}

/// Standard normal quantile (inverse CDF) $\Phi^{-1}(p)$ for $p \in [0, 1]$.
///
/// Retains full floating-point accuracy into the extreme tails down to
/// `p = f64::from_bits(1)` (`~5e-324`) without premature clamping.
#[inline]
#[must_use]
pub fn normal_inv_cdf<F: Float>(p: F) -> F {
    F::from_f64(normal_inv_cdf_f64(p.to_f64()))
}

// Keep unused-import-clean if scale_pow2 isn't needed directly here.
const _: fn(f64, i32) -> f64 = scale_pow2;

#[cfg(test)]
mod tests {
    use super::*;

    fn ulp_diff(a: f64, b: f64) -> u64 {
        assert!(a.is_finite() && b.is_finite(), "non-finite: {a} vs {b}");

        if a.to_bits() >> 63 != b.to_bits() >> 63 {
            if a == 0.0 && b == 0.0 {
                return 0;
            }
            return u64::MAX;
        }

        a.to_bits().abs_diff(b.to_bits())
    }

    #[test]
    fn erf_erfc_and_erfcx_hit_known_values_and_tails() {
        assert_eq!(erf(0.0_f64).to_bits(), 0.0_f64.to_bits());
        assert_eq!(erf(-0.0_f64).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(erfc(0.0_f64), 1.0);
        assert_eq!(erfcx(0.0_f64), 1.0);
        assert_eq!(erf(f64::INFINITY), 1.0);
        assert_eq!(erf(f64::NEG_INFINITY), -1.0);
        assert_eq!(erfc(f64::INFINITY), 0.0);
        assert_eq!(erfc(f64::NEG_INFINITY), 2.0);
        assert!(erf(f64::NAN).is_nan());
        assert!(erfc(f64::NAN).is_nan());

        // High-precision reference values from 60-digit Decimal arithmetic.
        let erf_cases = [
            (0.5_f64, 0.520_499_877_813_046_5_f64),
            (1.0, 0.842_700_792_949_714_9),
            (2.0, 0.995_322_265_018_952_7),
            (-1.5, -0.966_105_146_475_310_8),
        ];

        for (x, expected) in erf_cases {
            assert!(
                ulp_diff(erf(x), expected) <= 2,
                "erf({x}) = {} expected {expected}",
                erf(x)
            );
        }

        let erfc_cases = [
            (1.0_f64, 0.157_299_207_050_285_16_f64),
            (3.0, 2.209_049_699_858_543_8e-5),
            (5.0, 1.537_459_794_428_035e-12),
            (10.0, 2.088_487_583_762_544_6e-45),
            (20.0, 5.395_865_611_607_901e-176),
            (26.0, 5.663_192_408_856_143e-296),
        ];

        for (x, expected) in erfc_cases {
            assert!(
                ulp_diff(erfc(x), expected) <= 2,
                "erfc({x}) = {} expected {expected} (ulp={})",
                erfc(x),
                ulp_diff(erfc(x), expected)
            );
        }

        // f32 dispatch works cleanly.
        assert!((erf(1.0_f32) - 0.842_700_8_f32).abs() <= 2.0 * f32::EPSILON);
    }

    #[test]
    fn erfinv_and_erfcinv_invert_across_central_and_deep_tail_regimes() {
        assert_eq!(erfinv(0.0_f64).to_bits(), 0.0_f64.to_bits());
        assert_eq!(erfinv(-0.0_f64).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(erfinv(1.0_f64), f64::INFINITY);
        assert_eq!(erfinv(-1.0_f64), f64::NEG_INFINITY);
        assert!(erfinv(1.01_f64).is_nan());
        assert!(erfinv(-1.01_f64).is_nan());

        assert_eq!(erfcinv(0.0_f64), f64::INFINITY);
        assert_eq!(erfcinv(1.0_f64), 0.0);
        assert_eq!(erfcinv(2.0_f64), f64::NEG_INFINITY);
        assert!(erfcinv(-0.1_f64).is_nan());
        assert!(erfcinv(2.1_f64).is_nan());

        for x in [-1.0, -0.7, -0.01, -1.0e-12, 1.0e-12, 0.25, 0.75, 1.0] {
            let y = erf(x);
            let back = erfinv(y);

            assert!(
                ulp_diff(back, x) <= 3,
                "erfinv(erf({x})) = {back} (ulp={})",
                ulp_diff(back, x)
            );
        }

        // Large arguments stay well-conditioned through erfcinv(erfc(x)).
        for x in [1.0, 2.5, 4.5, 10.0, 20.0, 26.0] {
            let back = erfcinv(erfc(x));

            assert!(
                ulp_diff(back, x) <= 3,
                "erfcinv(erfc({x})) = {back} (ulp={})",
                ulp_diff(back, x)
            );
        }

        for p in [
            1.999_999_f64,
            1.5,
            1.0 - 1.0e-12,
            0.5,
            0.1,
            1.0e-10,
            1.0e-50,
            1.0e-150,
            1.0e-300,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
        ] {
            let x = erfcinv(p);
            assert!(x.is_finite(), "erfcinv({p}) not finite: {x}");

            if p >= 1.0e-290 {
                let back = erfc(x);
                let rel = (back - p).abs() / p;

                assert!(rel <= 1.0e-13, "erfc(erfcinv({p})) = {back}, rel={rel}");
            }
        }
    }

    #[test]
    fn gamma_and_ln_beta_handle_poles_reflection_and_large_scales() {
        assert_eq!(tgamma(1.0_f64), 1.0);
        assert_eq!(tgamma(5.0_f64), 24.0);
        assert_eq!(tgamma(23.0_f64), EXACT_FACTORIAL[22]);
        assert!(ulp_diff(tgamma(0.5_f64), SQRT_PI) <= 2);
        assert!(ulp_diff(tgamma(-0.5_f64), -2.0 * SQRT_PI) <= 2);
        assert!(ulp_diff(tgamma(-1.5_f64), 4.0 * SQRT_PI / 3.0) <= 2);

        // Poles and infinities.
        assert_eq!(tgamma(0.0_f64), f64::INFINITY);
        assert_eq!(tgamma(-0.0_f64), f64::NEG_INFINITY);
        assert!(tgamma(-1.0_f64).is_nan());
        assert!(tgamma(-5.0_f64).is_nan());
        assert!(tgamma(f64::NEG_INFINITY).is_nan());
        assert_eq!(tgamma(f64::INFINITY), f64::INFINITY);

        assert_eq!(lgamma(0.0_f64), f64::INFINITY);
        assert_eq!(lgamma(-3.0_f64), f64::INFINITY);
        assert_eq!(lgamma(f64::NEG_INFINITY), f64::INFINITY);
        assert_eq!(lgamma(1.0_f64), 0.0);
        assert_eq!(lgamma(2.0_f64), 0.0);

        // Near zeros x = 1 and x = 2: lgamma'(1) = -γ, lgamma'(2) = 1 - γ.
        // Use an exact power-of-two step so 1.0 + h and 2.0 + h are exact.
        let h = scale_pow2(1.0, -40);
        let d1 = lgamma(1.0 + h) / h;
        let d2 = lgamma(2.0 + h) / h;

        assert!((d1 + DD_EULER_GAMMA.rounded()).abs() <= 1.0e-10);
        assert!((d2 - (1.0 - DD_EULER_GAMMA.rounded())).abs() <= 1.0e-10);

        // ln_beta symmetry, exact values, and large-argument stability.
        assert!(ulp_diff(ln_beta(0.5_f64, 0.5), core::f64::consts::PI.ln()) <= 2);
        assert!(ulp_diff(ln_beta(2.0_f64, 3.0), (1.0_f64 / 12.0).ln()) <= 2);
        assert_eq!(ln_beta(3.5_f64, 7.25), ln_beta(7.25_f64, 3.5));

        // B(1, q) = 1/q => ln B(1, 1e15) = -ln(1e15).
        let q = 1.0e15_f64;

        assert!(ulp_diff(ln_beta(1.0, q), -q.ln()) <= 2);

        // Large equal arguments without overflow: B(n, n) ~ sqrt(pi/n) * 2^(1 - 2n).
        let big = 1.0e100_f64;
        let lb_big = ln_beta(big, big);

        assert!(lb_big.is_finite());
        assert!(((lb_big / (-2.0 * big * core::f64::consts::LN_2)) - 1.0).abs() <= 1.0e-14);
        assert!(ln_beta(0.0_f64, 1.0).is_nan());
        assert!(ln_beta(-1.0_f64, 2.0).is_nan());
        assert_eq!(ln_beta(1.0_f64, f64::INFINITY), f64::NEG_INFINITY);
    }

    #[test]
    fn normal_cdf_and_inv_cdf_are_accurate_down_to_1e_300_tails() {
        assert_eq!(normal_cdf(0.0_f64), 0.5);
        assert_eq!(normal_inv_cdf(0.5_f64), 0.0);
        assert_eq!(normal_inv_cdf(0.0_f64), f64::NEG_INFINITY);
        assert_eq!(normal_inv_cdf(1.0_f64), f64::INFINITY);
        assert!(normal_inv_cdf(-0.1_f64).is_nan());
        assert!(normal_inv_cdf(1.1_f64).is_nan());

        // Extreme left tail down to p ~ 1e-300 and smallest subnormal.
        for p in [
            f64::from_bits(1),
            1.0e-300,
            1.0e-100,
            1.0e-20,
            1.0e-6,
            0.05,
            0.25,
            0.5 - 1.0e-12,
            0.5 + 1.0e-12,
            0.75,
            0.999_999,
            1.0 - 1.0e-15,
        ] {
            let x = normal_inv_cdf(p);

            assert!(x.is_finite(), "normal_inv_cdf({p}) not finite: {x}");

            if (1.0e-290..=1.0 - 1.0e-14).contains(&p) {
                let back = normal_cdf(x);
                let scale = p.min(1.0 - p);

                assert!(
                    (back - p).abs() <= 1.0e-13 * scale,
                    "round-trip failed at p={p}: x={x}, cdf={back}"
                );
            }
        }

        // Verify extreme tail p = 1e-300 against 80-digit reference value.
        let z300 = normal_inv_cdf(1.0e-300_f64);

        assert!(ulp_diff(z300, -37.047_096_299_361_2) <= 2, "z300 = {z300}");
    }
}

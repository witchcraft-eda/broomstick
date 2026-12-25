//! Pure-Rust IEEE-754 floating-point math used when `feature = "std"` is disabled.
//!
//! When `std` is enabled (the default), all methods forward directly to the
//! platform's standard library implementations.

#![cfg(not(feature = "std"))]

use core::f64::consts::{FRAC_2_PI, FRAC_PI_2, FRAC_PI_4, LN_2, LN_10, LOG2_E, PI};

/// Exact Veltkamp/Dekker two-product residual `a * b - p` for normal `a, b`
/// whose magnitudes do not overflow `2^27 * a` (for example normalized fractions
/// in `[0.5, 1.0)`).
#[inline]
pub(crate) const fn dekker_two_prod_err(a: f64, b: f64, p: f64) -> f64 {
    const SPLIT: f64 = 134_217_729.0; // 2^27 + 1

    let ca = SPLIT * a;
    let ah = ca - (ca - a);
    let al = a - ah;

    let cb = SPLIT * b;
    let bh = cb - (cb - b);
    let bl = b - bh;

    ((ah * bh - p) + ah * bl + al * bh) + al * bl
}

/// Pure-Rust `mul_add` fallback for `f64`.
///
/// Uses Dekker splitting directly in the safe normal band and prescales via
/// exact power-of-two decomposition at extreme exponents so `two_prod(a, b)`
/// retains exact residuals and intermediate product overflow does not corrupt
/// finite fused sums.
#[inline]
pub(crate) fn f64_mul_add(a: f64, b: f64, c: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() || !c.is_finite() || a == 0.0 || b == 0.0 {
        return a * b + c;
    }

    let aa = a.abs();
    let ba = b.abs();

    // Fast path: Dekker splitting cannot overflow or lose bits to subnormals.
    if (1e-145..=1e145).contains(&aa) && (1e-145..=1e145).contains(&ba) {
        let p = a * b;
        let err = dekker_two_prod_err(a, b, p);
        let sum = p + c;
        let v = sum - p;
        let sum_err = (p - (sum - v)) + (c - v);

        return sum + (sum_err + err);
    }

    // Prescale both factors into [1.0, 2.0) so the two-product decomposition
    // `(pm + em) * 2^pe` is exact across the full IEEE-754 exponent range.
    let (am, ae) = crate::scaled::decompose(a);
    let (bm, be) = crate::scaled::decompose(b);
    let pm = am * bm;
    let em = dekker_two_prod_err(am, bm, pm);
    let pe = ae + be;

    if c == 0.0 {
        return crate::scaled::scale_pow2(pm, pe) + c;
    }

    let (cm, ce) = crate::scaled::decompose(c);
    let shift = if pe >= ce { pe } else { ce };
    let p_s = crate::scaled::scale_pow2(pm, pe - shift);
    let e_s = crate::scaled::scale_pow2(em, pe - shift);
    let c_s = crate::scaled::scale_pow2(cm, ce - shift);

    let sum = p_s + c_s;
    let v = sum - p_s;
    let sum_err = (p_s - (sum - v)) + (c_s - v);

    crate::scaled::scale_pow2(sum + (sum_err + e_s), shift)
}

/// Pure-Rust `mul_add` fallback for `f32`, computed in `f64` for full accuracy.
#[inline]
pub(crate) fn f32_mul_add(a: f32, b: f32, c: f32) -> f32 {
    let prod = f64::from(a) * f64::from(b);
    (prod + f64::from(c)) as f32
}

#[inline]
pub(crate) fn f64_trunc(x: f64) -> f64 {
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32 - 1023;

    if exp < 0 {
        return f64::from_bits(bits & (1_u64 << 63));
    }

    if exp >= 52 {
        return x;
    }

    let mask = !((1_u64 << (52 - exp)) - 1);
    f64::from_bits(bits & mask)
}

#[inline]
pub(crate) fn f64_floor(x: f64) -> f64 {
    let t = f64_trunc(x);
    if x < t { t - 1.0 } else { t }
}

#[inline]
pub(crate) fn f64_ceil(x: f64) -> f64 {
    let t = f64_trunc(x);
    if x > t { t + 1.0 } else { t }
}

#[inline]
pub(crate) fn f64_round(x: f64) -> f64 {
    if !x.is_finite() || x.abs() >= 4_503_599_627_370_496.0 {
        return x;
    }

    let t = f64_trunc(x);
    let rem = x - t;

    if rem >= 0.5 {
        t + 1.0
    } else if rem <= -0.5 {
        t - 1.0
    } else {
        t
    }
}

#[inline]
pub(crate) fn f64_round_ties_even(x: f64) -> f64 {
    if !x.is_finite() || x.abs() >= 4_503_599_627_370_496.0 {
        return x;
    }

    let t = f64_trunc(x);
    let rem = x - t;
    let abs_rem = rem.abs();

    if abs_rem > 0.5 {
        if rem > 0.0 { t + 1.0 } else { t - 1.0 }
    } else if abs_rem == 0.5 {
        if (t * 0.5) == f64_trunc(t * 0.5) {
            t
        } else if rem > 0.0 {
            t + 1.0
        } else {
            t - 1.0
        }
    } else {
        t
    }
}

#[inline]
pub(crate) fn f64_rem_euclid(x: f64, rhs: f64) -> f64 {
    let r = x % rhs;
    if r < 0.0 { r + rhs.abs() } else { r }
}

#[inline]
pub(crate) fn f64_div_euclid(x: f64, rhs: f64) -> f64 {
    let q = f64_trunc(x / rhs);

    if x % rhs < 0.0 {
        if rhs > 0.0 { q - 1.0 } else { q + 1.0 }
    } else {
        q
    }
}

/// Bit-accurate `sqrt(x)` for `f64` using exponent scaling and Newton-Raphson.
pub(crate) fn f64_sqrt(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }

    if x == 0.0 || x.is_infinite() {
        return x;
    }

    let (mut m, mut e) = crate::scaled::decompose(x);

    if e & 1 != 0 {
        m *= 2.0;
        e -= 1;
    }

    // m in [0.5, 2.0)
    let mut y = 0.41731 + 0.59016 * m;

    for _ in 0..6 {
        y = y.midpoint(m / y);
    }

    crate::scaled::scale_pow2(y, e >> 1)
}

pub(crate) fn f64_cbrt(x: f64) -> f64 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }

    let sign = x.signum();
    let ax = x.abs();
    let (mut m, mut e) = crate::scaled::decompose(ax);
    let rem = e.rem_euclid(3);
    e -= rem;

    if rem == 1 {
        m *= 2.0;
    } else if rem == 2 {
        m *= 4.0;
    }

    let mut y = 0.5 + 0.5 * m;

    for _ in 0..7 {
        y = (2.0 * y + m / (y * y)) / 3.0;
    }

    sign * crate::scaled::scale_pow2(y, e / 3)
}

pub(crate) fn f64_hypot(x: f64, y: f64) -> f64 {
    let ax = x.abs();
    let ay = y.abs();

    if ax.is_infinite() || ay.is_infinite() {
        return f64::INFINITY;
    }

    if ax.is_nan() || ay.is_nan() {
        return f64::NAN;
    }

    let (hi, lo) = if ax >= ay { (ax, ay) } else { (ay, ax) };

    if hi == 0.0 {
        return 0.0;
    }

    let r = lo / hi;
    hi * f64_sqrt(1.0 + r * r)
}

pub(crate) fn f64_powi(mut base: f64, exp: i32) -> f64 {
    if exp == 0 {
        return 1.0;
    }

    let mut n = exp.unsigned_abs();

    if exp < 0 {
        base = 1.0 / base;
    }

    let mut acc = 1.0;

    while n > 0 {
        if n & 1 != 0 {
            acc *= base;
        }

        n >>= 1;

        if n > 0 {
            base *= base;
        }
    }

    acc
}

fn f64_exp_poly(r: f64) -> f64 {
    // Degree-13 Taylor polynomial on |r| <= ln(2)/2 ≈ 0.3466 gives < 0.5 ULP error.
    let mut poly = 1.0 / 6_227_020_800.0;

    for inv in [
        1.0 / 479_001_600.0,
        1.0 / 39_916_800.0,
        1.0 / 3_628_800.0,
        1.0 / 362_880.0,
        1.0 / 40_320.0,
        1.0 / 5_040.0,
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        0.5,
        1.0,
        1.0,
    ] {
        poly = poly * r + inv;
    }

    poly
}

fn f64_exp_shift(x: f64, shift: i32) -> f64 {
    const LN2_HI: f64 = 0.693_147_180_369_123_8;
    const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;

    if x.is_nan() {
        return f64::NAN;
    }

    if x > 709.782_712_893_384 + f64::from(shift.saturating_neg()) * LN_2 + 1.0 {
        return f64::INFINITY;
    }

    if x < -745.133_219_101_941_2 + f64::from(shift.saturating_neg()) * LN_2 - 1.0 {
        return 0.0;
    }

    let k = f64_round(x * LOG2_E);
    let r = (x - k * LN2_HI) - k * LN2_LO;

    crate::scaled::scale_pow2(f64_exp_poly(r), (k as i32).saturating_add(shift))
}

pub(crate) fn f64_exp(x: f64) -> f64 {
    f64_exp_shift(x, 0)
}

pub(crate) fn f64_exp2(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }

    if x >= 1024.0 {
        return f64::INFINITY;
    }

    if x <= -1075.0 {
        return 0.0;
    }

    let k = f64_round(x);
    let r = (x - k) * LN_2;

    crate::scaled::scale_pow2(f64_exp(r), k as i32)
}

pub(crate) fn f64_exp_m1(x: f64) -> f64 {
    if x == 0.0 || x.is_nan() {
        return x;
    }

    if x.abs() < 0.35 {
        // Degree-13 Taylor series for (exp(x) - 1) / x avoids cancellation near 0.
        let mut poly = 1.0 / 6_227_020_800.0;

        for inv in [
            1.0 / 479_001_600.0,
            1.0 / 39_916_800.0,
            1.0 / 3_628_800.0,
            1.0 / 362_880.0,
            1.0 / 40_320.0,
            1.0 / 5_040.0,
            1.0 / 720.0,
            1.0 / 120.0,
            1.0 / 24.0,
            1.0 / 6.0,
            0.5,
            1.0,
        ] {
            poly = poly * x + inv;
        }

        x * poly
    } else {
        f64_exp(x) - 1.0
    }
}

pub(crate) fn f64_ln(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }

    if x == 0.0 {
        return f64::NEG_INFINITY;
    }

    if x.is_infinite() {
        return f64::INFINITY;
    }

    let (mut m, mut e) = crate::scaled::decompose(x);

    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }

    // m in [sqrt(0.5), sqrt(2)], so |t| = |(m - 1)/(m + 1)| <= 0.1716.
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let mut poly = 1.0 / 23.0;

    for d in [21.0, 19.0, 17.0, 15.0, 13.0, 11.0, 9.0, 7.0, 5.0, 3.0, 1.0] {
        poly = poly * t2 + (1.0 / d);
    }

    let ln_m = 2.0 * t * poly;

    f64::from(e) * LN_2 + ln_m
}

pub(crate) fn f64_ln_1p(x: f64) -> f64 {
    if x.is_nan() || x < -1.0 {
        return f64::NAN;
    }

    if x == -1.0 {
        return f64::NEG_INFINITY;
    }

    if x.abs() < 0.3 {
        // |u| = |x / (2 + x)| <= 0.3 / 1.7 ≈ 0.1765, matching f64_ln's convergence band.
        let u = x / (2.0 + x);
        let u2 = u * u;
        let mut poly = 1.0 / 23.0;

        for d in [21.0, 19.0, 17.0, 15.0, 13.0, 11.0, 9.0, 7.0, 5.0, 3.0, 1.0] {
            poly = poly * u2 + (1.0 / d);
        }

        2.0 * u * poly
    } else {
        f64_ln(1.0 + x)
    }
}

pub(crate) fn f64_log2(x: f64) -> f64 {
    f64_ln(x) * LOG2_E
}

pub(crate) fn f64_log10(x: f64) -> f64 {
    f64_ln(x) / LN_10
}

pub(crate) fn f64_log(x: f64, base: f64) -> f64 {
    f64_ln(x) / f64_ln(base)
}

fn f64_pow_positive(x: f64, y: f64) -> f64 {
    use crate::compensated::DoubleDouble;
    use crate::identity::One;

    const LN2_DD: DoubleDouble = DoubleDouble::new(LN_2, 2.319_046_813_846_299_6e-17);

    let (mut m, mut e) = crate::scaled::decompose(x);

    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }

    // Compute ln(x) in double-double precision so y * ln(x) retains > 53 fractional
    // bits even when |y * ln(x)| reaches 700.
    let m_dd = DoubleDouble::from(m);
    let t = (m_dd - DoubleDouble::ONE) / (m_dd + DoubleDouble::ONE);
    let t2 = t * t;
    let mut poly = DoubleDouble::ONE / DoubleDouble::from(29.0);

    for d in [
        27.0, 25.0, 23.0, 21.0, 19.0, 17.0, 15.0, 13.0, 11.0, 9.0, 7.0, 5.0, 3.0, 1.0,
    ] {
        poly = poly * t2 + (DoubleDouble::ONE / DoubleDouble::from(d));
    }

    let ln_x = DoubleDouble::from(f64::from(e)) * LN2_DD + DoubleDouble::from(2.0) * t * poly;
    let z = DoubleDouble::from(y) * ln_x;

    if z.rounded() > 710.5 {
        return f64::INFINITY;
    }

    if z.rounded() < -746.0 {
        return 0.0;
    }

    let k = f64_round(z.rounded() * LOG2_E);
    let r = z - DoubleDouble::from(k) * LN2_DD;
    let poly = f64_exp_poly(r.rounded());

    crate::scaled::scale_pow2(poly + poly * r.lo(), k as i32)
}

pub(crate) fn f64_powf(x: f64, y: f64) -> f64 {
    if y == 0.0 || x == 1.0 {
        return 1.0;
    }

    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }

    if y == f64_trunc(y) && y.abs() <= f64::from(i32::MAX) && y.abs() <= 1024.0 {
        return f64_powi(x, y as i32);
    }

    if x == 0.0 {
        return if y > 0.0 { 0.0 } else { f64::INFINITY };
    }

    if y.is_infinite() {
        let ax = x.abs();

        return if ax == 1.0 {
            1.0
        } else if (ax > 1.0) == (y > 0.0) {
            f64::INFINITY
        } else {
            0.0
        };
    }

    if x.is_infinite() {
        let mag = if y > 0.0 { f64::INFINITY } else { 0.0 };

        if x < 0.0 && y == f64_trunc(y) && (y * 0.5) != f64_trunc(y * 0.5) {
            return -mag;
        }

        return mag;
    }

    if x < 0.0 {
        if y == f64_trunc(y) {
            let mag = f64_pow_positive(-x, y);
            let even = (y * 0.5) == f64_trunc(y * 0.5);

            return if even { mag } else { -mag };
        }

        return f64::NAN;
    }

    f64_pow_positive(x, y)
}

/// Exact Payne-Hanek range reduction of `x` modulo `π/2` for large finite `|x| >= 2^20`.
///
/// Returns `(quadrant, r)` with `quadrant ∈ 0..4` and `r ∈ [-π/4, π/4]`.
fn payne_hanek_reduce(x: f64) -> (i32, f64) {
    // Word 0 is the integer part (0); word k (k >= 1) is floor(2^(64k) / (2π)) mod 2^64.
    const INV_TAU: [u64; 20] = [
        0x0000_0000_0000_0000,
        0x28be_60db_9391_054a,
        0x7f09_d5f4_7d4d_3770,
        0x36d8_a566_4f10_e410,
        0x7f94_58ea_f7ae_f158,
        0x6dc9_1b8e_9093_74b8,
        0x0192_4bba_8274_6487,
        0x3f87_7ac7_2c4a_69cf,
        0xba20_8d7d_4bae_d121,
        0x3a67_1c09_ad17_df90,
        0x4e64_758e_60d4_ce7d,
        0x2721_17e2_ef7e_4a0e,
        0xc7fe_25ff_f781_6603,
        0xfbcb_c462_d682_9b47,
        0xdb4d_9fb3_c9f2_c26d,
        0xd3d1_8fd9_a797_fa8b,
        0x5d49_eeb1_faf9_7c5e,
        0xcf41_ce7d_e294_a4ba,
        0x9afe_d7ec_47e3_5742,
        0x1580_cc11_bf1e_daea,
    ];

    let bits = x.abs().to_bits();
    let significand = u128::from((bits & ((1_u64 << 52) - 1)) | (1_u64 << 52));
    let exponent = ((bits >> 52) as usize) - 1023;
    let start = 64 + exponent - 52;
    let words = &INV_TAU[start / 64..];
    let shift = start % 64;

    let word = |i: usize| {
        let pair = (u128::from(words[i]) << 64) | u128::from(words[i + 1]);
        (pair << shift) >> 64
    };

    let high = (word(0) << 64) | word(1);
    let carry = (word(2) * significand) >> 64;
    let turns = high.wrapping_mul(significand).wrapping_add(carry);
    let turns = if x.is_sign_negative() {
        turns.wrapping_neg()
    } else {
        turns
    };

    let quadrant = (turns.wrapping_add(1_u128 << 125) >> 126) as i32;
    let remainder = (turns << 2) as i128;
    let angle = (remainder as f64) * crate::scaled::scale_pow2(FRAC_PI_2, -128);

    (quadrant, angle)
}

/// Simultaneous sine and cosine via quadrant reduction to `[-π/4, π/4]`.
pub(crate) fn f64_sin_cos(x: f64) -> (f64, f64) {
    // Three-part Cody-Waite reduction modulo π/2 (33 + 33 + 53 = 119 bits).
    const PIO2_HI: f64 = 1.570_796_326_734_125_6;
    const PIO2_MID: f64 = 6.077_100_506_303_966e-11;
    const PIO2_LO: f64 = 2.022_266_248_795_950_6e-21;

    if !x.is_finite() {
        return (f64::NAN, f64::NAN);
    }

    if x == 0.0 {
        return (x, 1.0);
    }

    let (q, r) = if x.abs() >= 1_048_576.0 {
        payne_hanek_reduce(x)
    } else {
        let q_f = f64_round(x * FRAC_2_PI);
        let r = ((x - q_f * PIO2_HI) - q_f * PIO2_MID) - q_f * PIO2_LO;
        ((f64_rem_euclid(q_f, 4.0) as i32) & 3, r)
    };
    let r2 = r * r;

    let s = r
        + (r * r2)
            * (-1.0 / 6.0
                + r2 * (1.0 / 120.0
                    + r2 * (-1.0 / 5_040.0
                        + r2 * (1.0 / 362_880.0
                            + r2 * (-1.0 / 39_916_800.0
                                + r2 * (1.0 / 6_227_020_800.0
                                    + r2 * (-1.0 / 1_307_674_368_000.0
                                        + r2 / 355_687_428_096_000.0)))))));

    let c = 1.0
        + r2 * (-0.5
            + r2 * (1.0 / 24.0
                + r2 * (-1.0 / 720.0
                    + r2 * (1.0 / 40_320.0
                        + r2 * (-1.0 / 3_628_800.0
                            + r2 * (1.0 / 479_001_600.0
                                + r2 * (-1.0 / 87_178_291_200.0 + r2 / 20_922_789_888_000.0)))))));

    match q {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

pub(crate) fn f64_sin(x: f64) -> f64 {
    f64_sin_cos(x).0
}

pub(crate) fn f64_cos(x: f64) -> f64 {
    f64_sin_cos(x).1
}

pub(crate) fn f64_tan(x: f64) -> f64 {
    let (s, c) = f64_sin_cos(x);
    s / c
}

pub(crate) fn f64_atan(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }

    let sign = x.signum();
    let ax = x.abs();

    if ax.is_infinite() {
        return sign * FRAC_PI_2;
    }

    // Reduce to [0, tan(π/8) ≈ 0.4142] using two identities.
    let (offset, z) = if ax > 2.414_213_562_373_095 {
        (FRAC_PI_2, -1.0 / ax)
    } else if ax > 0.414_213_562_373_095_03 {
        (FRAC_PI_4, (ax - 1.0) / (ax + 1.0))
    } else {
        (0.0, ax)
    };

    // Euler's rapidly convergent series:
    // atan(z) = (z / (1 + z^2)) * Σ (2n)!! / (2n + 1)!! * (z^2 / (1 + z^2))^n
    let z2 = z * z;
    let u = z2 / (1.0 + z2);
    let mut term = 1.0;
    let mut sum = 1.0;

    for n in 1..=28 {
        term *= (2.0 * n as f64) / (2.0 * n as f64 + 1.0) * u;
        sum += term;

        if term.abs() < 1e-18 {
            break;
        }
    }

    let atan_z = (z / (1.0 + z2)) * sum;

    sign * (offset + atan_z)
}

pub(crate) fn f64_atan2(y: f64, x: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }

    if x > 0.0 {
        f64_atan(y / x)
    } else if x < 0.0 {
        if y.is_sign_negative() {
            f64_atan(y / x) - PI
        } else {
            f64_atan(y / x) + PI
        }
    } else if y > 0.0 {
        FRAC_PI_2
    } else if y < 0.0 {
        -FRAC_PI_2
    } else if x.is_sign_negative() {
        PI.copysign(y)
    } else {
        0.0_f64.copysign(y)
    }
}

pub(crate) fn f64_asin(x: f64) -> f64 {
    if x.is_nan() || !(-1.0..=1.0).contains(&x) {
        return f64::NAN;
    }

    f64_atan2(x, f64_sqrt((1.0 - x) * (1.0 + x)))
}

pub(crate) fn f64_acos(x: f64) -> f64 {
    if x.is_nan() || !(-1.0..=1.0).contains(&x) {
        return f64::NAN;
    }

    f64_atan2(f64_sqrt((1.0 - x) * (1.0 + x)), x)
}

pub(crate) fn f64_sinh(x: f64) -> f64 {
    if x == 0.0 || x.is_nan() {
        return x;
    }

    let ax = x.abs();

    if ax > 20.0 {
        x.signum() * f64_exp_shift(ax, -1)
    } else {
        let t = f64_exp_m1(ax);
        x.signum() * t.midpoint(t / (t + 1.0))
    }
}

pub(crate) fn f64_cosh(x: f64) -> f64 {
    let ax = x.abs();

    if ax > 20.0 {
        f64_exp_shift(ax, -1)
    } else {
        let e = f64_exp(ax);
        e.midpoint(1.0 / e)
    }
}

pub(crate) fn f64_tanh(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }

    if x > 20.0 {
        return 1.0;
    }

    if x < -20.0 {
        return -1.0;
    }

    let e2 = f64_exp_m1(2.0 * x);
    e2 / (e2 + 2.0)
}

pub(crate) fn f64_asinh(x: f64) -> f64 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }

    let ax = x.abs();
    let r = if ax > 1e8 {
        f64_ln(ax) + LN_2
    } else if ax < 2.0 {
        f64_ln_1p(ax + ax * ax / (1.0 + f64_sqrt(1.0 + ax * ax)))
    } else {
        f64_ln(ax + f64_sqrt(ax * ax + 1.0))
    };

    r.copysign(x)
}

pub(crate) fn f64_acosh(x: f64) -> f64 {
    if x.is_nan() || x < 1.0 {
        return f64::NAN;
    }

    if x > 1e8 {
        f64_ln(x) + LN_2
    } else if x < 2.0 {
        let t = x - 1.0;
        f64_ln_1p(t + f64_sqrt(t * (x + 1.0)))
    } else {
        f64_ln(x + f64_sqrt((x - 1.0) * (x + 1.0)))
    }
}

pub(crate) fn f64_atanh(x: f64) -> f64 {
    if x.is_nan() || !(-1.0..=1.0).contains(&x) {
        return f64::NAN;
    }

    if x == 1.0 {
        return f64::INFINITY;
    }

    if x == -1.0 {
        return f64::NEG_INFINITY;
    }

    0.5 * f64_ln_1p((2.0 * x) / (1.0 - x))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ulp_distance(a: f64, b: f64) -> u64 {
        if a.is_nan() && b.is_nan() {
            return 0;
        }

        if a == b {
            return 0;
        }

        if !a.is_finite() || !b.is_finite() || a.is_sign_negative() != b.is_sign_negative() {
            return u64::MAX;
        }

        a.to_bits().abs_diff(b.to_bits())
    }

    #[test]
    fn mul_add_preserves_exact_two_prod_residuals_at_extreme_exponents() {
        let pairs = [
            (1.0 + 1e-10, 1.0 + 3e-11),
            (1e200, 1e-100),
            (1e-200, 1e100),
            (1e250 * 1.3, 1e-250 * 1.7),
            (1e-300 * 1.1, 1e300 * 1.9),
            (f64::MIN_POSITIVE, 1.0 + f64::EPSILON),
            (f64::from_bits(0x0000_0000_0010_0003), 1e100),
            (1e300, 1e-300 * PI),
        ];

        for (a, b) in pairs {
            let p = a * b;
            let got = f64_mul_add(a, b, -p);
            let expected = a.mul_add(b, -p);

            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "two_prod mismatch for ({a:e}, {b:e})"
            );
        }

        // Intermediate product overflow where the fused sum remains finite.
        assert_eq!(f64_mul_add(f64::MAX, 2.0, -f64::MAX), f64::MAX);
        assert_eq!(f64_mul_add(-f64::MAX, 2.0, f64::MAX), -f64::MAX);

        // Signed-zero propagation.
        assert!(f64_mul_add(-0.0, 1.0, -0.0).is_sign_negative());
        assert!(f64_mul_add(0.0, 1.0, -0.0).is_sign_positive());
    }

    #[test]
    fn elementary_and_rounding_functions_match_std_within_tight_ulp_bounds() {
        // Rounding and Euclidean operations.
        for x in [
            -3.5, -2.5, -1.5, -0.5, -0.0, 0.0, 0.5, 1.5, 2.5, 3.5, 1e16, -1e16,
        ] {
            assert_eq!(f64_trunc(x).to_bits(), x.trunc().to_bits());
            assert_eq!(f64_floor(x).to_bits(), x.floor().to_bits());
            assert_eq!(f64_ceil(x).to_bits(), x.ceil().to_bits());
            assert_eq!(f64_round(x).to_bits(), x.round().to_bits());
            assert_eq!(
                f64_round_ties_even(x).to_bits(),
                x.round_ties_even().to_bits()
            );
        }

        // sqrt, cbrt, hypot across subnormals and extremes.
        for x in [
            -0.0_f64,
            0.0,
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            0.25,
            2.0,
            PI,
            1e200,
            f64::MAX,
        ] {
            assert!(
                ulp_distance(f64_sqrt(x), x.sqrt()) <= 1,
                "sqrt({x:e}): got {:e}, expected {:e}",
                f64_sqrt(x),
                x.sqrt()
            );
            assert!(
                ulp_distance(f64_cbrt(x), x.cbrt()) <= 2,
                "cbrt({x:e}): got {:e}, expected {:e}",
                f64_cbrt(x),
                x.cbrt()
            );
            assert!(ulp_distance(f64_cbrt(-x), (-x).cbrt()) <= 2, "cbrt(-{x:e})");
        }

        assert_eq!(f64_sqrt(-0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(f64_hypot(f64::NAN, f64::INFINITY), f64::INFINITY);
        assert!(ulp_distance(f64_hypot(1e200, 1e200), 1e200_f64.hypot(1e200)) <= 2);
        assert!(ulp_distance(f64_hypot(1e-200, 1e-200), 1e-200_f64.hypot(1e-200)) <= 2);

        // exp, exp2, exp_m1.
        for x in [
            -740.0_f64, -100.0, -1.0, -0.01, -2e-4, -1e-6, -0.0, 0.0, 1e-6, 2e-4, 0.01, 1.0, 100.0,
            709.0,
        ] {
            assert!(
                ulp_distance(f64_exp(x), x.exp()) <= 4,
                "exp({x}): got {:e}, expected {:e}",
                f64_exp(x),
                x.exp()
            );
            assert!(
                ulp_distance(f64_exp_m1(x), x.exp_m1()) <= 4,
                "exp_m1({x}): got {:e}, expected {:e}",
                f64_exp_m1(x),
                x.exp_m1()
            );
        }

        assert_eq!(f64_exp_m1(-0.0).to_bits(), (-0.0_f64).to_bits());

        for x in [-1070.0_f64, -10.5, -0.25, 0.0, 0.5, 10.25, 1023.0] {
            assert!(
                ulp_distance(f64_exp2(x), x.exp2()) <= 4,
                "exp2({x}): got {:e}, expected {:e}",
                f64_exp2(x),
                x.exp2()
            );
        }

        // ln, ln_1p, log2, log10.
        for x in [
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            1e-100,
            0.5,
            1.0,
            2.0,
            1e100,
            f64::MAX,
        ] {
            assert!(
                ulp_distance(f64_ln(x), x.ln()) <= 4,
                "ln({x:e}): got {:e}, expected {:e}",
                f64_ln(x),
                x.ln()
            );
            assert!(ulp_distance(f64_log2(x), x.log2()) <= 6, "log2({x:e})");
            assert!(ulp_distance(f64_log10(x), x.log10()) <= 6, "log10({x:e})");
        }

        for x in [
            -0.99_f64, -0.5, -0.01, -2e-4, -1e-8, -0.0, 0.0, 1e-8, 2e-4, 0.01, 0.5, 10.0,
        ] {
            assert!(ulp_distance(f64_ln_1p(x), x.ln_1p()) <= 4, "ln_1p({x})");
        }

        assert_eq!(f64_ln_1p(-0.0).to_bits(), (-0.0_f64).to_bits());

        // Trig & inverse trig.
        for i in -100..=100 {
            let x = f64::from(i) * 0.137;
            let (s, c) = f64_sin_cos(x);

            assert!(ulp_distance(s, x.sin()) <= 4, "sin({x})");
            assert!(ulp_distance(c, x.cos()) <= 4, "cos({x})");
            assert!(ulp_distance(f64_tan(x), x.tan()) <= 8, "tan({x})");
            assert!(ulp_distance(f64_atan(x), x.atan()) <= 4, "atan({x})");
        }

        assert_eq!(f64_sin_cos(-0.0).0.to_bits(), (-0.0_f64).to_bits());
        assert_eq!(f64_sin_cos(-0.0).1, 1.0);

        // Large-argument Payne-Hanek trig reduction all the way to f64::MAX.
        for x in [
            1_048_576.0_f64,
            -1_048_576.5,
            1e7,
            -1e10,
            1e20,
            -1e50,
            1e100,
            -1e300,
            f64::MAX,
            -f64::MAX,
        ] {
            let (s, c) = f64_sin_cos(x);

            assert!(
                ulp_distance(s, x.sin()) <= 2,
                "sin({x:e}): got {s:e}, expected {:e}",
                x.sin()
            );
            assert!(
                ulp_distance(c, x.cos()) <= 2,
                "cos({x:e}): got {c:e}, expected {:e}",
                x.cos()
            );
        }

        for x in [-1.0_f64, -0.9, -0.5, -0.1, 0.0, 0.1, 0.5, 0.9, 1.0] {
            assert!(ulp_distance(f64_asin(x), x.asin()) <= 4, "asin({x})");
            assert!(ulp_distance(f64_acos(x), x.acos()) <= 4, "acos({x})");
        }

        // Hyperbolic including extreme range (700 < |x| < 710.47) and near-zero transition.
        for x in [
            -710.0_f64, -25.0, -1.0, -0.01, -2e-4, -1e-6, 0.0, 1e-6, 2e-4, 0.01, 1.0, 25.0, 710.0,
        ] {
            assert!(
                ulp_distance(f64_sinh(x), x.sinh()) <= 6,
                "sinh({x}): got {:e}, expected {:e}",
                f64_sinh(x),
                x.sinh()
            );
            assert!(
                ulp_distance(f64_cosh(x), x.cosh()) <= 6,
                "cosh({x}): got {:e}, expected {:e}",
                f64_cosh(x),
                x.cosh()
            );
            assert!(ulp_distance(f64_tanh(x), x.tanh()) <= 6, "tanh({x})");
            assert!(ulp_distance(f64_asinh(x), x.asinh()) <= 6, "asinh({x})");
        }

        for x in [1.0_f64, 1.00001, 1.0001, 1.1, 2.0, 1e5, 1e12] {
            assert!(ulp_distance(f64_acosh(x), x.acosh()) <= 6, "acosh({x})");
        }

        for x in [-0.999_f64, -0.5, -1e-6, 0.0, 1e-6, 0.5, 0.999] {
            assert!(ulp_distance(f64_atanh(x), x.atanh()) <= 6, "atanh({x})");
        }

        // powf special cases.
        assert_eq!(f64_powf(-1.0, f64::INFINITY), 1.0);
        assert_eq!(f64_powf(-1.0, f64::NEG_INFINITY), 1.0);
        assert!(ulp_distance(f64_powf(2.5, 3.7), 2.5_f64.powf(3.7)) <= 8);
    }
}

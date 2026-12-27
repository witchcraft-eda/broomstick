//! Exponential, logarithmic, power, root, and Euclidean norm fallbacks for `f64`.

use core::f64::consts::{LN_2, LN_10, LOG2_E, SQRT_2};

use super::fma::{decompose, scale_pow2};
use super::{f64_round, f64_trunc};

const LN2_HI: f64 = 0.693_147_180_369_123_8;
const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;

/// Bit-exact IEEE-754 correctly rounded `sqrt(x)` for `f64` using `u128::isqrt`.
pub(crate) fn f64_sqrt(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }

    if x == 0.0 || x.is_infinite() {
        return x;
    }

    let bits = x.to_bits();
    let exp_raw = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & 0x000f_ffff_ffff_ffff;

    let (mut sig, mut e) = if exp_raw == 0 {
        // Subnormal: normalize MSB to bit 52. `frac` is non-zero because `x != 0.0`.
        let shift = frac.leading_zeros() - 11;
        (u128::from(frac << shift), -1022 - (shift as i32))
    } else {
        (u128::from(frac | (1_u64 << 52)), exp_raw - 1023)
    };

    if e & 1 != 0 {
        sig <<= 1;
        e -= 1;
    }

    // `sig` in [2^52, 2^54 - 2], `e` even in [-1074, 1022].
    // `radicand = sig << 54` is even with 107..=108 bits, so `q = isqrt(radicand)`
    // yields 53 significand bits plus 1 half-ULP guard bit. Exact ties cannot occur
    // because an odd `q` cannot satisfy `q * q == radicand`, so `(q + 1) >> 1` gives
    // exact IEEE-754 round-to-nearest-even across every `f64` bit pattern.
    let q = (sig << 54).isqrt();
    let m = ((q + 1) >> 1) as u64;
    let out_exp = ((e >> 1) + 1023) as u64;

    f64::from_bits((out_exp << 52) | (m & 0x000f_ffff_ffff_ffff))
}

pub(crate) fn f64_cbrt(x: f64) -> f64 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }

    let sign = x.signum();
    let ax = x.abs();
    let (mut m, mut e) = decompose(ax);
    let rem = e.rem_euclid(3);
    e -= rem;

    if rem == 1 {
        m *= 2.0;
    } else if rem == 2 {
        m *= 4.0;
    }

    let mut y = 0.7 + 0.2 * m;

    for _ in 0..7 {
        y = (2.0 * y + m / (y * y)) / 3.0;
    }

    sign * scale_pow2(y, e / 3)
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

    if exp.unsigned_abs() > 4 {
        return f64_powf(base, f64::from(exp));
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

pub(super) fn f64_exp_shift(x: f64, shift: i32) -> f64 {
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

    scale_pow2(f64_exp_poly(r), (k as i32).saturating_add(shift))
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

    scale_pow2(f64_exp(r), k as i32)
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

/// Decompose positive finite `x` into `(e, ln_m)` with `ln(x) = e * ln(2) + ln_m`.
fn f64_ln_parts(x: f64) -> (i32, f64) {
    let (mut m, mut e) = decompose(x);

    if m > SQRT_2 {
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

    (e, 2.0 * t * poly)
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

    let (e, ln_m) = f64_ln_parts(x);
    let ef = f64::from(e);

    ef * LN2_HI + (ef * LN2_LO + ln_m)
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
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }

    if x == 0.0 {
        return f64::NEG_INFINITY;
    }

    if x.is_infinite() {
        return f64::INFINITY;
    }

    let (e, ln_m) = f64_ln_parts(x);

    f64::from(e) + ln_m * LOG2_E
}

pub(crate) fn f64_log10(x: f64) -> f64 {
    f64_ln(x) / LN_10
}

pub(crate) fn f64_log(x: f64, base: f64) -> f64 {
    f64_ln(x) / f64_ln(base)
}

#[inline]
fn is_odd_integer(y: f64) -> bool {
    y.is_finite() && y == f64_trunc(y) && (y * 0.5) != f64_trunc(y * 0.5)
}

fn f64_pow_positive(x: f64, y: f64) -> f64 {
    use crate::compensated::DoubleDouble;
    use crate::identity::One;

    const LN2_DD: DoubleDouble = DoubleDouble::new(LN_2, 2.319_046_813_846_299_6e-17);

    let (mut m, mut e) = decompose(x);

    if m > SQRT_2 {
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

    scale_pow2(poly + poly * r.lo(), k as i32)
}

pub(crate) fn f64_powf(x: f64, y: f64) -> f64 {
    if y == 0.0 || x == 1.0 {
        return 1.0;
    }

    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }

    if y == f64_trunc(y) && y.abs() <= 4.0 {
        return f64_powi(x, y as i32);
    }

    if x == 0.0 {
        let mag = if y > 0.0 { 0.0 } else { f64::INFINITY };

        return if x.is_sign_negative() && is_odd_integer(y) {
            -mag
        } else {
            mag
        };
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

        if x < 0.0 && is_odd_integer(y) {
            return -mag;
        }

        return mag;
    }

    if x < 0.0 {
        if y == f64_trunc(y) {
            let mag = f64_pow_positive(-x, y);

            return if is_odd_integer(y) { -mag } else { mag };
        }

        return f64::NAN;
    }

    f64_pow_positive(x, y)
}

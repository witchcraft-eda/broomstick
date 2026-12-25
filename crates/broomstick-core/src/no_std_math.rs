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
/// Uses Dekker splitting when inputs fit safely so `two_prod(a, b)` remains
/// accurate in `no_std`; falls back to `a * b + c` near extreme exponents.
#[inline]
pub(crate) fn f64_mul_add(a: f64, b: f64, c: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() || !c.is_finite() {
        return a * b + c;
    }

    let p = a * b;

    if !p.is_finite() {
        return p + c;
    }

    // Check that Dekker splitting of `a` and `b` cannot overflow or lose bits to subnormals.
    let aa = a.abs();
    let ba = b.abs();

    if (1e-145..=1e145).contains(&aa) && (1e-145..=1e145).contains(&ba) {
        let err = dekker_two_prod_err(a, b, p);
        let sum = p + c;
        let v = sum - p;
        let sum_err = (p - (sum - v)) + (c - v);

        sum + (sum_err + err)
    } else {
        p + c
    }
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
        y = 0.5 * (y + m / y);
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

pub(crate) fn f64_exp(x: f64) -> f64 {
    const LN2_HI: f64 = 0.693_147_180_369_123_8;
    const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;

    if x.is_nan() {
        return f64::NAN;
    }

    if x > 709.782_712_893_384 {
        return f64::INFINITY;
    }

    if x < -745.133_219_101_941_2 {
        return 0.0;
    }

    let k = f64_round(x * LOG2_E);
    let r = (x - k * LN2_HI) - k * LN2_LO;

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

    crate::scaled::scale_pow2(poly, k as i32)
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
    if x.abs() < 1e-4 {
        let x2 = x * x;
        x + x2 * (0.5 + x * (1.0 / 6.0 + x * (1.0 / 24.0 + x * (1.0 / 120.0 + x / 720.0))))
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

    if x.abs() < 1e-4 {
        let u = x / (2.0 + x);
        let u2 = u * u;
        2.0 * u * (1.0 + u2 * (1.0 / 3.0 + u2 * (1.0 / 5.0 + u2 * (1.0 / 7.0 + u2 / 9.0))))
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

    if x < 0.0 {
        if y == f64_trunc(y) {
            let mag = f64_exp(y * f64_ln(-x));
            let even = (y * 0.5) == f64_trunc(y * 0.5);
            return if even { mag } else { -mag };
        }

        return f64::NAN;
    }

    f64_exp(y * f64_ln(x))
}

/// Simultaneous sine and cosine via quadrant reduction to `[-π/4, π/4]`.
pub(crate) fn f64_sin_cos(x: f64) -> (f64, f64) {
    // Cody-Waite reduction modulo π/2.
    const PIO2_HI: f64 = 1.570_796_326_734_125_6;
    const PIO2_MID: f64 = 6.077_100_506_506_192e-11;
    const PIO2_LO: f64 = 2.022_266_248_795_950_6e-21;

    if !x.is_finite() {
        return (f64::NAN, f64::NAN);
    }

    let q_f = f64_round(x * FRAC_2_PI);
    let r = ((x - q_f * PIO2_HI) - q_f * PIO2_MID) - q_f * PIO2_LO;
    let q = (f64_rem_euclid(q_f, 4.0) as i32) & 3;
    let r2 = r * r;

    let s = r
        * (1.0
            + r2 * (-1.0 / 6.0
                + r2 * (1.0 / 120.0
                    + r2 * (-1.0 / 5_040.0
                        + r2 * (1.0 / 362_880.0
                            + r2 * (-1.0 / 39_916_800.0
                                + r2 * (1.0 / 6_227_020_800.0
                                    + r2 * (-1.0 / 1_307_674_368_000.0
                                        + r2 / 355_687_428_096_000.0))))))));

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
    if x.abs() < 1e-4 {
        let x2 = x * x;
        x * (1.0 + x2 * (1.0 / 6.0 + x2 / 120.0))
    } else if x.abs() > 20.0 {
        0.5 * x.signum() * f64_exp(x.abs())
    } else {
        let e = f64_exp(x);
        0.5 * (e - 1.0 / e)
    }
}

pub(crate) fn f64_cosh(x: f64) -> f64 {
    let ax = x.abs();

    if ax > 20.0 {
        0.5 * f64_exp(ax)
    } else {
        let e = f64_exp(ax);
        0.5 * (e + 1.0 / e)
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
    } else if ax < 1e-4 {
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

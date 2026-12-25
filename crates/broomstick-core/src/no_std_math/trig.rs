//! Trigonometric and inverse trigonometric fallbacks for `f64`.

use core::f64::consts::{FRAC_2_PI, FRAC_PI_2, FRAC_PI_4, PI};

use super::exp_log::f64_sqrt;
use super::fma::scale_pow2;
use super::{f64_rem_euclid, f64_round};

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
    let angle = (remainder as f64) * scale_pow2(FRAC_PI_2, -128);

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
    // Euler's series coefficients `c_n = (2n)!! / (2n + 1)!!` for n = 20..=0.
    const EULER_COEFFS: [f64; 21] = [
        1.945_450_277_536_005e-1,
        1.994_086_534_474_405e-1,
        2.046_562_495_907_942e-1,
        2.103_411_454_127_607_2e-1,
        2.165_276_496_896_066e-1,
        2.232_941_387_424_068e-1,
        2.307_372_767_004_870_5e-1,
        2.389_778_937_255_044_3e-1,
        2.481_693_511_764_854e-1,
        2.585_097_408_088_389_3e-1,
        2.702_601_835_728_770_7e-1,
        2.837_731_927_515_209e-1,
        2.995_383_701_266_054_5e-1,
        3.182_595_182_595_182_6e-1,
        3.409_923_409_923_41e-1,
        3.694_083_694_083_694e-1,
        4.063_492_063_492_063_5e-1,
        4.571_428_571_428_571_3e-1,
        5.333_333_333_333_333e-1,
        6.666_666_666_666_666e-1,
        1.0,
    ];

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

    // Since |z| <= tan(π/8), u = z^2 / (1 + z^2) <= 0.14645 and the n=21 term is < 1e-18.
    let z2 = z * z;
    let u = z2 / (1.0 + z2);
    let mut sum = 1.900_207_247_825_865_3e-1;

    for c in EULER_COEFFS {
        sum = sum * u + c;
    }

    let atan_z = (z / (1.0 + z2)) * sum;

    sign * (offset + atan_z)
}

pub(crate) fn f64_atan2(y: f64, x: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }

    if y.is_infinite() {
        let angle = if x.is_infinite() {
            if x.is_sign_positive() {
                FRAC_PI_4
            } else {
                3.0 * FRAC_PI_4
            }
        } else {
            FRAC_PI_2
        };

        return angle.copysign(y);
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

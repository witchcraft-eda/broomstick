use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, LN_2, PI};
use std::vec::Vec;

use super::*;

fn ulp_f64(a: f64, b: f64) -> u64 {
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

fn ulp_f32(a: f32, b: f32) -> u32 {
    if a.is_nan() && b.is_nan() {
        return 0;
    }

    if a == b {
        return 0;
    }

    if !a.is_finite() || !b.is_finite() || a.is_sign_negative() != b.is_sign_negative() {
        return u32::MAX;
    }

    a.to_bits().abs_diff(b.to_bits())
}

fn assert_bits_f64(got: f64, expected: f64, label: &str) {
    if expected.is_nan() {
        assert!(got.is_nan(), "{label}: expected NaN, got {got:?}");
    } else {
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "{label}: got {got:?} ({:#018x}), expected {expected:?} ({:#018x})",
            got.to_bits(),
            expected.to_bits()
        );
    }
}

fn assert_bits_f32(got: f32, expected: f32, label: &str) {
    if expected.is_nan() {
        assert!(got.is_nan(), "{label}: expected NaN, got {got:?}");
    } else {
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "{label}: got {got:?} ({:#010x}), expected {expected:?} ({:#010x})",
            got.to_bits(),
            expected.to_bits()
        );
    }
}

fn assert_ulp_f64(got: f64, expected: f64, max_ulp: u64, label: &str) {
    let dist = ulp_f64(got, expected);
    assert!(
        dist <= max_ulp,
        "{label}: got {got:e} ({:#018x}), expected {expected:e} ({:#018x}), ulp={dist} > {max_ulp}",
        got.to_bits(),
        expected.to_bits()
    );
}

fn assert_ulp_f32(got: f32, expected: f32, max_ulp: u32, label: &str) {
    let dist = ulp_f32(got, expected);
    assert!(
        dist <= max_ulp,
        "{label}: got {got:e} ({:#010x}), expected {expected:e} ({:#010x}), ulp={dist} > {max_ulp}",
        got.to_bits(),
        expected.to_bits()
    );
}

fn log_spaced_f64(min_exp: i32, max_exp: i32, steps: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(steps);

    for i in 0..steps {
        let frac = (i as f64) / ((steps - 1) as f64);
        let exp = f64::from(min_exp) + frac * f64::from(max_exp - min_exp);
        out.push(2.0_f64.powf(exp));
    }

    out
}

fn log_spaced_f32(min_exp: i32, max_exp: i32, steps: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(steps);

    for i in 0..steps {
        let frac = (i as f64) / ((steps - 1) as f64);
        let exp = f64::from(min_exp) + frac * f64::from(max_exp - min_exp);
        out.push(2.0_f64.powf(exp) as f32);
    }

    out
}

fn positive_f64_grid() -> Vec<f64> {
    let mut xs = Vec::new();

    // Subnormals and MIN_POSITIVE neighborhood.
    xs.extend([
        f64::from_bits(1),
        f64::from_bits(7),
        f64::MIN_POSITIVE / f64::from(1_u32 << 20),
        f64::MIN_POSITIVE.next_down(),
        f64::MIN_POSITIVE,
        f64::MIN_POSITIVE.next_up(),
    ]);

    // Log-spaced sweep across the full normal range.
    xs.extend(log_spaced_f64(-1020, 1020, 240));

    // Binade boundaries.
    for exp in [
        -1022_i32, -500, -100, -53, -20, -2, -1, 0, 1, 2, 10, 20, 52, 100, 500, 1022,
    ] {
        let p = crate::scaled::scale_pow2(1.0, exp);
        xs.extend([p.next_down(), p, p.next_up()]);
    }

    // Near-zero, near-1, near-sqrt(2), and near-MAX points.
    xs.extend([
        1e-300,
        1e-100,
        1e-16,
        1e-8,
        1e-4,
        0.01,
        0.25,
        0.349,
        0.35,
        0.351,
        0.5,
        core::f64::consts::FRAC_1_SQRT_2,
        1.0_f64.next_down(),
        1.0,
        1.0_f64.next_up(),
        1.0 + 1e-12,
        1.0 + 1e-6,
        core::f64::consts::SQRT_2.next_down(),
        core::f64::consts::SQRT_2,
        core::f64::consts::SQRT_2.next_up(),
        2.0,
        PI,
        10.0,
        100.0,
        f64::MAX.next_down(),
        f64::MAX,
    ]);

    xs
}

fn positive_f32_grid() -> Vec<f32> {
    let mut xs = Vec::new();

    xs.extend([
        f32::from_bits(1),
        f32::from_bits(7),
        f32::MIN_POSITIVE / (1_u32 << 12) as f32,
        f32::MIN_POSITIVE.next_down(),
        f32::MIN_POSITIVE,
        f32::MIN_POSITIVE.next_up(),
    ]);

    xs.extend(log_spaced_f32(-125, 125, 180));

    for exp in [
        -126_i32, -60, -24, -10, -2, -1, 0, 1, 2, 10, 20, 24, 60, 126,
    ] {
        let p = crate::scaled::scale_pow2(1.0, exp) as f32;
        xs.extend([p.next_down(), p, p.next_up()]);
    }

    xs.extend([
        1e-35_f32,
        1e-15,
        1e-6,
        1e-3,
        0.25,
        0.35,
        0.5,
        1.0_f32.next_down(),
        1.0,
        1.0_f32.next_up(),
        core::f32::consts::SQRT_2,
        2.0,
        core::f32::consts::PI,
        10.0,
        100.0,
        f32::MAX.next_down(),
        f32::MAX,
    ]);

    xs
}

#[test]
fn f64_and_f32_mul_add_match_std_across_extremes_and_specials() {
    let pairs_f64 = [
        (1.0 + 1e-10, 1.0 + 3e-11),
        (1e200, 1e-100),
        (1e-200, 1e100),
        (1e250 * 1.3, 1e-250 * 1.7),
        (1e-300 * 1.1, 1e300 * 1.9),
        (f64::MIN_POSITIVE, 1.0 + f64::EPSILON),
        (f64::from_bits(0x0000_0000_0010_0003), 1e100),
        (1e300, 1e-300 * PI),
        (1e-145 * 1.3, 1e-145 * 1.7),
        (1e145 * 1.3, 1e145 * 1.7),
    ];

    for (a, b) in pairs_f64 {
        let p = a * b;
        assert_bits_f64(
            f64_mul_add(a, b, -p),
            a.mul_add(b, -p),
            "f64 two_prod residual",
        );
    }

    let triples_f64 = [
        (f64::MAX, 2.0, -f64::MAX),
        (-f64::MAX, 2.0, f64::MAX),
        (1e145, 1e145, f64::MAX),
        (1e145, 1e145, -f64::MAX),
        (f64::MAX, f64::MAX, f64::NEG_INFINITY),
        (f64::MAX, f64::MAX, f64::INFINITY),
        (0.0, f64::INFINITY, 1.0),
        (f64::INFINITY, 1.0, f64::NEG_INFINITY),
        (-0.0, 1.0, -0.0),
        (0.0, 1.0, -0.0),
        (-0.0, -1.0, -0.0),
        (1.0, 1.0, -1.0),
        (-1.0, 1.0, 1.0),
        (f64::NAN, 1.0, 2.0),
        (1.0, f64::NAN, 2.0),
        (1.0, 2.0, f64::NAN),
        (f64::from_bits(1), 2.0, -f64::from_bits(1)),
        (1e308, 0.5, 1e308),
    ];

    for (a, b, c) in triples_f64 {
        assert_bits_f64(f64_mul_add(a, b, c), a.mul_add(b, c), "f64 mul_add");
    }

    let pairs_f32 = [
        (1.0_f32 + 1e-5, 1.0 + 3e-6),
        (1e30_f32, 1e-20),
        (1e-30_f32, 1e20),
        (f32::MIN_POSITIVE, 1.0 + f32::EPSILON),
        (f32::from_bits(0x0000_1003), 1e15),
        (1e35_f32, 1e-35 * core::f32::consts::PI),
    ];

    for (a, b) in pairs_f32 {
        let p = a * b;
        assert_bits_f32(
            f32_mul_add(a, b, -p),
            a.mul_add(b, -p),
            "f32 two_prod residual",
        );
    }

    let triples_f32 = [
        (f32::MAX, 2.0, -f32::MAX),
        (-f32::MAX, 2.0, f32::MAX),
        (f32::MAX, f32::MAX, f32::NEG_INFINITY),
        (0.0, f32::INFINITY, 1.0),
        (f32::INFINITY, 1.0, f32::NEG_INFINITY),
        (-0.0, 1.0, -0.0),
        (0.0, 1.0, -0.0),
        (f32::NAN, 1.0, 2.0),
        (1.0, f32::NAN, 2.0),
        (1.0, 2.0, f32::NAN),
        (f32::from_bits(1), 2.0, -f32::from_bits(1)),
    ];

    for (a, b, c) in triples_f32 {
        assert_bits_f32(f32_mul_add(a, b, c), a.mul_add(b, c), "f32 mul_add");
    }
}

#[test]
fn f64_and_f32_rounding_and_euclidean_ops_match_std_bit_for_bit() {
    let f64_vals = [
        f64::NAN,
        f64::NEG_INFINITY,
        f64::INFINITY,
        -f64::MAX,
        f64::MAX,
        -4_503_599_627_370_496.0,
        -4_503_599_627_370_495.5,
        4_503_599_627_370_495.5,
        4_503_599_627_370_496.0,
        -3.5,
        -2.5,
        -1.5,
        -1.0,
        (-0.5_f64).next_down(),
        -0.5,
        (-0.5_f64).next_up(),
        -0.25,
        -f64::MIN_POSITIVE,
        -f64::from_bits(1),
        -0.0,
        0.0,
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        0.25,
        0.5_f64.next_down(),
        0.5,
        0.5_f64.next_up(),
        1.0,
        1.5,
        2.5,
        3.5,
    ];

    for x in f64_vals {
        assert_bits_f64(f64_trunc(x), x.trunc(), "f64_trunc");
        assert_bits_f64(f64_floor(x), x.floor(), "f64_floor");
        assert_bits_f64(f64_ceil(x), x.ceil(), "f64_ceil");
        assert_bits_f64(f64_round(x), x.round(), "f64_round");
        assert_bits_f64(
            f64_round_ties_even(x),
            x.round_ties_even(),
            "f64_round_ties_even",
        );
    }

    for &a in &[-7.5_f64, -7.0, -0.25, -0.0, 0.0, 0.25, 7.0, 7.5] {
        for &b in &[-3.0_f64, -0.5, 0.5, 3.0] {
            assert_bits_f64(f64_rem_euclid(a, b), a.rem_euclid(b), "f64_rem_euclid");
            assert_bits_f64(f64_div_euclid(a, b), a.div_euclid(b), "f64_div_euclid");
        }
    }

    let f32_vals = [
        f32::NAN,
        f32::NEG_INFINITY,
        f32::INFINITY,
        -f32::MAX,
        f32::MAX,
        -8_388_608.0_f32,
        -8_388_607.5,
        8_388_607.5,
        8_388_608.0,
        -3.5,
        -2.5,
        -1.5,
        (-0.5_f32).next_down(),
        -0.5,
        (-0.5_f32).next_up(),
        -f32::from_bits(1),
        -0.0,
        0.0,
        f32::from_bits(1),
        0.5_f32.next_down(),
        0.5,
        0.5_f32.next_up(),
        1.5,
        2.5,
        3.5,
    ];

    for x in f32_vals {
        assert_bits_f32(f32_trunc(x), x.trunc(), "f32_trunc");
        assert_bits_f32(f32_floor(x), x.floor(), "f32_floor");
        assert_bits_f32(f32_ceil(x), x.ceil(), "f32_ceil");
        assert_bits_f32(f32_round(x), x.round(), "f32_round");
        assert_bits_f32(
            f32_round_ties_even(x),
            x.round_ties_even(),
            "f32_round_ties_even",
        );
    }

    for &a in &[-7.5_f32, -7.0, -0.25, -0.0, 0.0, 0.25, 7.0, 7.5] {
        for &b in &[-3.0_f32, -0.5, 0.5, 3.0] {
            assert_bits_f32(f32_rem_euclid(a, b), a.rem_euclid(b), "f32_rem_euclid");
            assert_bits_f32(f32_div_euclid(a, b), a.div_euclid(b), "f32_div_euclid");
        }
    }
}

#[test]
fn f64_and_f32_roots_and_hypot_sweep_and_specials() {
    for x in positive_f64_grid() {
        assert_ulp_f64(f64_sqrt(x), x.sqrt(), 1, "f64_sqrt");
        assert_ulp_f64(f64_cbrt(x), x.cbrt(), 2, "f64_cbrt(+)");
        assert_ulp_f64(f64_cbrt(-x), (-x).cbrt(), 2, "f64_cbrt(-)");
    }

    for x in [
        -0.0_f64,
        0.0,
        -1.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ] {
        assert_bits_f64(f64_sqrt(x), x.sqrt(), "f64_sqrt special");
        assert_bits_f64(f64_cbrt(x), x.cbrt(), "f64_cbrt special");
    }

    for x in positive_f32_grid() {
        assert_ulp_f32(f32_sqrt(x), x.sqrt(), 1, "f32_sqrt");
        assert_ulp_f32(f32_cbrt(x), x.cbrt(), 1, "f32_cbrt(+)");
        assert_ulp_f32(f32_cbrt(-x), (-x).cbrt(), 1, "f32_cbrt(-)");
    }

    for x in [
        -0.0_f32,
        0.0,
        -1.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ] {
        assert_bits_f32(f32_sqrt(x), x.sqrt(), "f32_sqrt special");
        assert_bits_f32(f32_cbrt(x), x.cbrt(), "f32_cbrt special");
    }

    let hypot_pairs_f64 = [
        (0.0, 0.0),
        (-0.0, -0.0),
        (-0.0, 3.0),
        (3.0, 4.0),
        (-3.0, -4.0),
        (1e300, 1e300),
        (1e300, 1e-300),
        (1e-300, 1e-300),
        (f64::MAX / 2.0, f64::MAX / 2.0),
        (f64::MAX, f64::MAX),
        (f64::MIN_POSITIVE, f64::MIN_POSITIVE),
        (f64::from_bits(3), f64::from_bits(4)),
        (f64::from_bits(1), f64::from_bits(1)),
        (f64::NAN, f64::INFINITY),
        (f64::NAN, f64::NEG_INFINITY),
        (f64::INFINITY, f64::NAN),
        (f64::NAN, 1.0),
        (1.0, f64::NAN),
    ];

    for (x, y) in hypot_pairs_f64 {
        assert_ulp_f64(f64_hypot(x, y), x.hypot(y), 2, "f64_hypot");
    }

    assert_bits_f64(
        f64_hypot(-0.0, -0.0),
        (-0.0_f64).hypot(-0.0),
        "f64_hypot(-0,-0)",
    );

    let hypot_pairs_f32 = [
        (0.0_f32, 0.0),
        (-0.0, -0.0),
        (3.0, 4.0),
        (1e35, 1e35),
        (1e35, 1e-35),
        (1e-35, 1e-35),
        (f32::MAX / 2.0, f32::MAX / 2.0),
        (f32::MAX, f32::MAX),
        (f32::MIN_POSITIVE, f32::MIN_POSITIVE),
        (f32::from_bits(3), f32::from_bits(4)),
        (f32::NAN, f32::INFINITY),
        (f32::NAN, f32::NEG_INFINITY),
        (f32::NAN, 1.0),
    ];

    for (x, y) in hypot_pairs_f32 {
        assert_ulp_f32(f32_hypot(x, y), x.hypot(y), 1, "f32_hypot");
    }

    assert_bits_f32(
        f32_hypot(-0.0, -0.0),
        (-0.0_f32).hypot(-0.0),
        "f32_hypot(-0,-0)",
    );
}

#[test]
fn f64_and_f32_exp_and_log_sweep_and_specials() {
    let mut exp_f64_vals = Vec::new();
    exp_f64_vals.extend([
        f64::NAN,
        f64::NEG_INFINITY,
        f64::INFINITY,
        -1000.0,
        -745.2,
        -745.1,
        -744.0,
        -709.0,
        -100.0,
        -1.0,
        -0.36,
        -0.35,
        -0.34,
        -0.01,
        -1e-8,
        -f64::MIN_POSITIVE,
        -f64::from_bits(1),
        -0.0,
        0.0,
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        1e-8,
        0.01,
        0.34,
        0.35,
        0.36,
        1.0,
        100.0,
        709.0,
        709.78,
        710.0,
        1000.0,
    ]);

    for x in log_spaced_f64(-60, 9, 200) {
        exp_f64_vals.push(x);
        exp_f64_vals.push(-x);
    }

    for x in exp_f64_vals {
        assert_ulp_f64(f64_exp(x), x.exp(), 4, "f64_exp");
        assert_ulp_f64(f64_exp_m1(x), x.exp_m1(), 4, "f64_exp_m1");
    }

    assert_bits_f64(f64_exp_m1(-0.0), (-0.0_f64).exp_m1(), "f64_exp_m1(-0)");

    let mut exp2_f64_vals = Vec::new();
    exp2_f64_vals.extend([
        f64::NAN,
        f64::NEG_INFINITY,
        f64::INFINITY,
        -1100.0,
        -1075.0,
        -1074.5,
        -1074.0,
        -1022.0,
        -10.5,
        -0.5,
        -0.0,
        0.0,
        0.5,
        10.5,
        1023.0,
        1_023.999_999_999_999_9,
        1024.0,
        2000.0,
    ]);

    for i in -150..=150 {
        exp2_f64_vals.push(f64::from(i) * 6.8);
    }

    for x in exp2_f64_vals {
        assert_ulp_f64(f64_exp2(x), x.exp2(), 4, "f64_exp2");
    }

    // ln, log2, log10, log across positive grid + specials.
    for x in positive_f64_grid() {
        assert_ulp_f64(f64_ln(x), x.ln(), 4, "f64_ln");
        assert_ulp_f64(f64_log2(x), x.log2(), 4, "f64_log2");
        assert_ulp_f64(f64_log10(x), x.log10(), 6, "f64_log10");
        assert_ulp_f64(f64_log(x, 3.0), x.log(3.0), 8, "f64_log(3)");
    }

    // Powers of two should have exact log2.
    for exp in [-1074_i32, -1022, -50, -1, 0, 1, 50, 1023] {
        let p = crate::scaled::scale_pow2(1.0, exp);
        assert_bits_f64(f64_log2(p), f64::from(exp), "f64_log2 exact power of 2");
    }

    for x in [
        -1.0_f64,
        -0.0,
        0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ] {
        assert_bits_f64(f64_ln(x), x.ln(), "f64_ln special");
        assert_bits_f64(f64_log2(x), x.log2(), "f64_log2 special");
        assert_bits_f64(f64_log10(x), x.log10(), "f64_log10 special");
    }

    let mut ln1p_f64_vals = Vec::new();
    ln1p_f64_vals.extend([
        f64::NAN,
        f64::NEG_INFINITY,
        -2.0,
        (-1.0_f64).next_down(),
        -1.0,
        (-1.0_f64).next_up(),
        -0.999_999,
        -0.5,
        -0.31,
        -0.3,
        -0.29,
        -1e-12,
        -f64::MIN_POSITIVE,
        -f64::from_bits(1),
        -0.0,
        0.0,
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        1e-12,
        0.29,
        0.3,
        0.31,
        1.0,
        1e10,
        1e100,
        f64::MAX,
        f64::INFINITY,
    ]);

    for x in log_spaced_f64(-50, 30, 160) {
        ln1p_f64_vals.push(x);

        if x < 0.9999 {
            ln1p_f64_vals.push(-x);
        }
    }

    for x in ln1p_f64_vals {
        assert_ulp_f64(f64_ln_1p(x), x.ln_1p(), 4, "f64_ln_1p");
    }

    assert_bits_f64(f64_ln_1p(-0.0), (-0.0_f64).ln_1p(), "f64_ln_1p(-0)");

    // f32 exp / log sweeps and specials.
    let mut exp_f32_vals = Vec::new();
    exp_f32_vals.extend([
        f32::NAN,
        f32::NEG_INFINITY,
        f32::INFINITY,
        -110.0_f32,
        -103.9,
        -88.0,
        -1.0,
        -0.35,
        -f32::from_bits(1),
        -0.0,
        0.0,
        f32::from_bits(1),
        0.35,
        1.0,
        88.0,
        88.72,
        90.0,
    ]);

    for x in log_spaced_f32(-30, 6, 120) {
        exp_f32_vals.push(x);
        exp_f32_vals.push(-x);
    }

    for x in exp_f32_vals {
        assert_ulp_f32(f32_exp(x), x.exp(), 1, "f32_exp");
        // Compare against `f64::exp_m1` rounded to `f32` because Windows UCRT `expm1f`
        // can deviate by 2 ULP (e.g. at `0.35_f32`).
        assert_ulp_f32(f32_exp_m1(x), f64::from(x).exp_m1() as f32, 1, "f32_exp_m1");
    }

    assert_bits_f32(f32_exp_m1(-0.0), (-0.0_f32).exp_m1(), "f32_exp_m1(-0)");

    for x in [
        f32::NAN,
        f32::NEG_INFINITY,
        f32::INFINITY,
        -155.0_f32,
        -149.5,
        -149.0,
        -126.0,
        -0.5,
        -0.0,
        0.0,
        0.5,
        127.0,
        127.999,
        128.0,
    ] {
        assert_ulp_f32(f32_exp2(x), x.exp2(), 1, "f32_exp2");
    }

    for x in positive_f32_grid() {
        assert_ulp_f32(f32_ln(x), x.ln(), 1, "f32_ln");
        assert_ulp_f32(f32_log2(x), x.log2(), 1, "f32_log2");
        assert_ulp_f32(f32_log10(x), x.log10(), 1, "f32_log10");
        assert_ulp_f32(f32_log(x, 3.0), x.log(3.0), 2, "f32_log(3)");
    }

    for x in [
        f32::NAN,
        f32::NEG_INFINITY,
        -1.0_f32,
        (-1.0_f32).next_up(),
        -0.5,
        -1e-6,
        -0.0,
        0.0,
        1e-6,
        0.5,
        100.0,
        f32::MAX,
        f32::INFINITY,
    ] {
        assert_ulp_f32(f32_ln_1p(x), x.ln_1p(), 1, "f32_ln_1p");
    }

    assert_bits_f32(f32_ln_1p(-0.0), (-0.0_f32).ln_1p(), "f32_ln_1p(-0)");
}

#[test]
fn f64_and_f32_powf_and_powi_sweep_and_specials() {
    let bases_f64 = [
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        1e-100,
        0.01,
        0.5,
        0.999_999,
        1.0,
        1.0 + 1e-10,
        1.5,
        2.0,
        2.5,
        10.0,
        1e100,
    ];
    let exps_f64 = [
        -10.5, -3.0, -1.5, -0.5, -0.0, 0.0, 0.25, 0.5, 1.5, 3.7, 10.25,
    ];

    for &x in &bases_f64 {
        for &y in &exps_f64 {
            assert_ulp_f64(f64_powf(x, y), x.powf(y), 8, "f64_powf grid");
        }
    }

    // IEEE special-value matrix for powf.
    let special_f64 = [
        (1.0, f64::NAN),
        (1.0, f64::INFINITY),
        (1.0, f64::NEG_INFINITY),
        (f64::NAN, 0.0),
        (f64::NAN, -0.0),
        (0.0, 0.0),
        (-0.0, 0.0),
        (-0.0, 1.0),
        (-0.0, 2.0),
        (-0.0, 3.0),
        (-0.0, 2001.0),
        (-0.0, 2002.0),
        (-0.0, -1.0),
        (-0.0, -2.0),
        (-0.0, -2001.0),
        (-0.0, -2002.0),
        (-0.0, 0.5),
        (-0.0, -0.5),
        (-0.0, f64::INFINITY),
        (-0.0, f64::NEG_INFINITY),
        (-1.0, f64::INFINITY),
        (-1.0, f64::NEG_INFINITY),
        (0.5, f64::INFINITY),
        (0.5, f64::NEG_INFINITY),
        (2.0, f64::INFINITY),
        (2.0, f64::NEG_INFINITY),
        (f64::INFINITY, 2.0),
        (f64::INFINITY, -2.0),
        (f64::NEG_INFINITY, 3.0),
        (f64::NEG_INFINITY, 2.0),
        (f64::NEG_INFINITY, 2001.0),
        (f64::NEG_INFINITY, -3.0),
        (f64::NEG_INFINITY, -2001.0),
        (f64::NEG_INFINITY, -2.0),
        (-2.0, 0.5),
        (-2.0, 3.0),
        (-2.0, 10.0),
        (-2.0, -5.0),
        (2.0, -1074.0),
        (2.0, -1075.0),
        (2.0, 1023.0),
        (2.0, 1024.0),
        (1.0 + 1e-10, 1000.0),
        (f64::from_bits(1), -0.5),
        (f64::MAX, 2.0),
        (f64::MAX, -1.0),
    ];

    for (x, y) in special_f64 {
        assert_ulp_f64(f64_powf(x, y), x.powf(y), 4, "f64_powf special");

        if x == -0.0 || x == f64::NEG_INFINITY {
            assert_bits_f64(f64_powf(x, y), x.powf(y), "f64_powf signed special");
        }
    }

    // f64_powi across positive/negative/zero/extreme exponents.
    // For |exp| > 4, compare against `x.powf(f64::from(exp))` because LLVM's `powi`
    // accumulates repeated-squaring drift (e.g. 12 ULP on `1.25_f64.powi(-1074)`),
    // whereas `f64_powi` delegates to DoubleDouble `f64_powf` and stays within <= 4 ULP.
    for &x in &[
        -f64::MAX,
        -2.5,
        -1.0,
        -0.0,
        0.0,
        0.5,
        1.0,
        1.25,
        2.0,
        1e100,
        f64::NAN,
    ] {
        for exp in [-1074_i32, -10, -3, -2, -1, 0, 1, 2, 3, 10, 50] {
            let expected = if exp.unsigned_abs() <= 4 {
                x.powi(exp)
            } else {
                x.powf(f64::from(exp))
            };

            assert_ulp_f64(f64_powi(x, exp), expected, 4, "f64_powi");
        }
    }

    assert_bits_f64(f64_powi(-0.0, 3), (-0.0_f64).powi(3), "f64_powi(-0, 3)");
    assert_bits_f64(f64_powi(-0.0, 2), (-0.0_f64).powi(2), "f64_powi(-0, 2)");
    assert_bits_f64(f64_powi(-0.0, -3), (-0.0_f64).powi(-3), "f64_powi(-0, -3)");
    assert_bits_f64(f64_powi(f64::NAN, 0), f64::NAN.powi(0), "f64_powi(NaN, 0)");

    // f32 powf & powi sweeps and specials.
    for &x in &[
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        0.25_f32,
        0.999,
        1.0,
        1.5,
        2.5,
        10.0,
        1e20,
    ] {
        for &y in &[-5.5_f32, -2.0, -0.5, 0.0, 0.5, 2.7, 5.25] {
            assert_ulp_f32(f32_powf(x, y), x.powf(y), 2, "f32_powf grid");
        }
    }

    for (x, y) in [
        (-0.0_f32, 3.0),
        (-0.0, 2.0),
        (-0.0, -3.0),
        (-0.0, -2001.0),
        (-1.0, f32::INFINITY),
        (f32::NEG_INFINITY, -3.0),
        (-2.0, 0.5),
        (-2.0, 5.0),
        (2.0, -149.0),
        (2.0, 127.0),
    ] {
        assert_bits_f32(f32_powf(x, y), x.powf(y), "f32_powf special");
    }

    for &x in &[-2.5_f32, -1.0, -0.0, 0.0, 0.5, 1.25, 2.0, f32::NAN] {
        for exp in [-149_i32, -10, -3, -2, -1, 0, 1, 2, 3, 10] {
            let expected = if exp.unsigned_abs() <= 4 {
                x.powi(exp)
            } else {
                x.powf(exp as f32)
            };

            assert_ulp_f32(f32_powi(x, exp), expected, 2, "f32_powi");
        }
    }
}

#[test]
fn f64_and_f32_trig_and_payne_hanek_sweep_and_specials() {
    // Dense sweep across [-50, 50] plus near-pole angles (multiples of pi/2) and subnormals.
    let mut angles_f64 = Vec::new();
    angles_f64.extend([
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -0.0,
        0.0,
        f64::from_bits(1),
        -f64::from_bits(1),
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        FRAC_PI_4.next_down(),
        FRAC_PI_4,
        FRAC_PI_4.next_up(),
        FRAC_PI_2.next_down(),
        FRAC_PI_2,
        FRAC_PI_2.next_up(),
        (-FRAC_PI_2).next_down(),
        -FRAC_PI_2,
        (-FRAC_PI_2).next_up(),
        PI.next_down(),
        PI,
        PI.next_up(),
        (3.0 * FRAC_PI_2).next_down(),
        3.0 * FRAC_PI_2,
        (3.0 * FRAC_PI_2).next_up(),
    ]);

    for i in -300..=300 {
        angles_f64.push(f64::from(i) * 0.137);
    }

    // Transition around the 2^20 Payne-Hanek threshold and all the way to +-f64::MAX.
    for exp in [
        19_i32, 20, 21, 25, 30, 40, 52, 63, 64, 100, 200, 500, 800, 1022, 1023,
    ] {
        let p = crate::scaled::scale_pow2(1.0, exp);

        for x in [p.next_down(), p, p.next_up(), p * 1.375, -p, -p * 1.625] {
            if x.is_finite() {
                angles_f64.push(x);
            }
        }
    }

    angles_f64.extend([
        f64::MAX,
        -f64::MAX,
        f64::MAX.next_down(),
        (-f64::MAX).next_up(),
    ]);

    for x in angles_f64 {
        let (s, c) = f64_sin_cos(x);
        assert_ulp_f64(s, x.sin(), 4, "f64_sin");
        assert_ulp_f64(c, x.cos(), 4, "f64_cos");
        assert_bits_f64(f64_sin(x), s, "f64_sin == sin_cos.0");
        assert_bits_f64(f64_cos(x), c, "f64_cos == sin_cos.1");
        assert_ulp_f64(f64_tan(x), x.tan(), 8, "f64_tan");
    }

    // Signed zero preservation.
    assert_bits_f64(f64_sin(-0.0), (-0.0_f64).sin(), "f64_sin(-0)");
    assert_bits_f64(f64_cos(-0.0), (-0.0_f64).cos(), "f64_cos(-0)");
    assert_bits_f64(f64_tan(-0.0), (-0.0_f64).tan(), "f64_tan(-0)");

    // f32 trig sweep including subnormals, near-poles, and Payne-Hanek up to +-f32::MAX.
    let mut angles_f32 = Vec::new();
    angles_f32.extend([
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0_f32,
        0.0,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MIN_POSITIVE,
        core::f32::consts::FRAC_PI_2.next_down(),
        core::f32::consts::FRAC_PI_2,
        core::f32::consts::FRAC_PI_2.next_up(),
        core::f32::consts::PI,
        f32::MAX,
        -f32::MAX,
        f32::MAX.next_down(),
        (-f32::MAX).next_up(),
    ]);

    for i in -150..=150 {
        angles_f32.push((i as f32) * 0.173);
    }

    for exp in [19_i32, 20, 21, 30, 50, 80, 120, 127] {
        let p = crate::scaled::scale_pow2(1.0, exp) as f32;
        angles_f32.extend([p.next_down(), p, p.next_up(), p * 1.5, -p, -p * 1.5]);
    }

    for x in angles_f32 {
        let (s, c) = f32_sin_cos(x);
        assert_ulp_f32(s, x.sin(), 1, "f32_sin");
        assert_ulp_f32(c, x.cos(), 1, "f32_cos");
        assert_bits_f32(f32_sin(x), s, "f32_sin == sin_cos.0");
        assert_bits_f32(f32_cos(x), c, "f32_cos == sin_cos.1");
        assert_ulp_f32(f32_tan(x), x.tan(), 2, "f32_tan");
    }

    assert_bits_f32(f32_sin(-0.0), (-0.0_f32).sin(), "f32_sin(-0)");
    assert_bits_f32(f32_tan(-0.0), (-0.0_f32).tan(), "f32_tan(-0)");
}

#[test]
fn f64_and_f32_inverse_trig_and_atan2_quadrant_matrix() {
    // asin & acos across [-1, 1] including branch cuts and out-of-domain inputs.
    let mut unit_f64 = Vec::new();
    unit_f64.extend([
        f64::NAN,
        f64::NEG_INFINITY,
        f64::INFINITY,
        (-1.0_f64).next_down(),
        -1.0,
        (-1.0_f64).next_up(),
        -0.999_999_9,
        -f64::MIN_POSITIVE,
        -f64::from_bits(1),
        -0.0,
        0.0,
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        0.999_999_9,
        1.0_f64.next_down(),
        1.0,
        1.0_f64.next_up(),
    ]);

    for i in -100..=100 {
        unit_f64.push(f64::from(i) * 0.0099);
    }

    for x in unit_f64 {
        assert_ulp_f64(f64_asin(x), x.asin(), 4, "f64_asin");
        assert_ulp_f64(f64_acos(x), x.acos(), 4, "f64_acos");
    }

    assert_bits_f64(f64_asin(-0.0), (-0.0_f64).asin(), "f64_asin(-0)");

    // atan across positive/negative grid including reduction boundaries tan(pi/8) & tan(3pi/8).
    let mut atan_f64_vals = positive_f64_grid();
    atan_f64_vals.extend([
        0.414_213_562_373_095_03_f64.next_down(),
        0.414_213_562_373_095_03,
        0.414_213_562_373_095_03_f64.next_up(),
        2.414_213_562_373_095_f64.next_down(),
        2.414_213_562_373_095,
        2.414_213_562_373_095_f64.next_up(),
    ]);

    for x in atan_f64_vals {
        assert_ulp_f64(f64_atan(x), x.atan(), 4, "f64_atan(+)");
        assert_ulp_f64(f64_atan(-x), (-x).atan(), 4, "f64_atan(-)");
    }

    for x in [-0.0_f64, 0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert_bits_f64(f64_atan(x), x.atan(), "f64_atan special");
    }

    // Complete atan2 quadrant, axis, infinity, and extreme-scale matrix for f64.
    let atan2_coords_f64 = [
        f64::NAN,
        f64::NEG_INFINITY,
        -f64::MAX,
        -1e300,
        -2.5,
        -1.0,
        -0.37,
        -1e-300,
        -f64::from_bits(1),
        -0.0,
        0.0,
        f64::from_bits(1),
        1e-300,
        0.37,
        1.0,
        2.5,
        1e300,
        f64::MAX,
        f64::INFINITY,
    ];

    for &y in &atan2_coords_f64 {
        for &x in &atan2_coords_f64 {
            let got = f64_atan2(y, x);
            let exp = y.atan2(x);

            if !x.is_finite() || !y.is_finite() || x == 0.0 || y == 0.0 {
                assert_bits_f64(got, exp, "f64_atan2 special");
            } else {
                assert_ulp_f64(got, exp, 4, "f64_atan2");
            }
        }
    }

    // f32 asin, acos, atan, atan2.
    for i in -50..=50 {
        let x = (i as f32) * 0.0199;
        assert_ulp_f32(f32_asin(x), x.asin(), 1, "f32_asin");
        assert_ulp_f32(f32_acos(x), x.acos(), 1, "f32_acos");
    }

    for x in [
        f32::NAN,
        (-1.0_f32).next_down(),
        -1.0,
        (-1.0_f32).next_up(),
        -0.0,
        0.0,
        1.0_f32.next_down(),
        1.0,
        1.0_f32.next_up(),
    ] {
        assert_ulp_f32(f32_asin(x), x.asin(), 1, "f32_asin special");
        assert_ulp_f32(f32_acos(x), x.acos(), 1, "f32_acos special");
    }

    assert_bits_f32(f32_asin(-0.0), (-0.0_f32).asin(), "f32_asin(-0)");

    for x in positive_f32_grid() {
        assert_ulp_f32(f32_atan(x), x.atan(), 1, "f32_atan(+)");
        assert_ulp_f32(f32_atan(-x), (-x).atan(), 1, "f32_atan(-)");
    }

    assert_bits_f32(f32_atan(-0.0), (-0.0_f32).atan(), "f32_atan(-0)");

    let atan2_coords_f32 = [
        f32::NAN,
        f32::NEG_INFINITY,
        -1e35_f32,
        -1.5,
        -1e-35,
        -0.0,
        0.0,
        1e-35,
        1.5,
        1e35,
        f32::INFINITY,
    ];

    for &y in &atan2_coords_f32 {
        for &x in &atan2_coords_f32 {
            let got = f32_atan2(y, x);
            let exp = y.atan2(x);

            assert_ulp_f32(got, exp, 1, "f32_atan2");

            if !exp.is_nan() {
                assert_eq!(
                    got.is_sign_negative(),
                    exp.is_sign_negative(),
                    "f32_atan2 sign mismatch for ({y:?}, {x:?})"
                );
            }
        }
    }
}

#[test]
fn f64_and_f32_hyperbolic_and_inverse_hyperbolic_sweep_and_specials() {
    let mut hyp_f64 = Vec::new();
    hyp_f64.extend([
        f64::NAN,
        f64::NEG_INFINITY,
        f64::INFINITY,
        -f64::MAX,
        -711.0,
        -710.47,
        -710.0,
        -709.0,
        -25.0,
        -20.1,
        -20.0,
        -19.9,
        -18.5,
        -2.0,
        -1.0,
        -0.35,
        -1e-8,
        -f64::MIN_POSITIVE,
        -f64::from_bits(1),
        -0.0,
        0.0,
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        1e-8,
        0.35,
        1.0,
        2.0,
        18.5,
        19.9,
        20.0,
        20.1,
        25.0,
        709.0,
        710.0,
        710.47,
        711.0,
        f64::MAX,
    ]);

    for x in log_spaced_f64(-60, 9, 180) {
        hyp_f64.push(x);
        hyp_f64.push(-x);
    }

    for x in hyp_f64 {
        assert_ulp_f64(f64_sinh(x), x.sinh(), 6, "f64_sinh");
        assert_ulp_f64(f64_cosh(x), x.cosh(), 6, "f64_cosh");
        assert_ulp_f64(f64_tanh(x), x.tanh(), 6, "f64_tanh");
        assert_ulp_f64(f64_asinh(x), x.asinh(), 6, "f64_asinh");
    }

    assert_bits_f64(f64_sinh(-0.0), (-0.0_f64).sinh(), "f64_sinh(-0)");
    assert_bits_f64(f64_tanh(-0.0), (-0.0_f64).tanh(), "f64_tanh(-0)");
    assert_bits_f64(f64_asinh(-0.0), (-0.0_f64).asinh(), "f64_asinh(-0)");
    assert_bits_f64(f64_cosh(0.0), 1.0, "f64_cosh(0)");

    // acosh including branch cut at x = 1 and extreme large x.
    let mut acosh_f64 = Vec::new();
    acosh_f64.extend([
        f64::NAN,
        f64::NEG_INFINITY,
        -1.0,
        0.0,
        1.0_f64.next_down(),
        1.0,
        1.0_f64.next_up(),
        1.0 + 1e-12,
        1.0 + 1e-6,
        1.5,
        2.0_f64.next_down(),
        2.0,
        2.0_f64.next_up(),
        1e8_f64.next_down(),
        1e8,
        1e8_f64.next_up(),
        1e100,
        f64::MAX,
        f64::INFINITY,
    ]);

    for x in log_spaced_f64(0, 1000, 150) {
        acosh_f64.push(x);
    }

    for x in acosh_f64 {
        assert_ulp_f64(f64_acosh(x), x.acosh(), 6, "f64_acosh");
    }

    // atanh including both poles at -1 and +1 (and their immediate float neighbors!).
    let mut atanh_f64 = Vec::new();
    atanh_f64.extend([
        f64::NAN,
        f64::NEG_INFINITY,
        f64::INFINITY,
        (-1.0_f64).next_down(),
        -1.0,
        (-1.0_f64).next_up(),
        -0.999_999_999,
        -0.5,
        -1e-10,
        -f64::MIN_POSITIVE,
        -f64::from_bits(1),
        -0.0,
        0.0,
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        1e-10,
        0.5,
        0.999_999_999,
        1.0_f64.next_down(),
        1.0,
        1.0_f64.next_up(),
    ]);

    for i in -100..=100 {
        atanh_f64.push(f64::from(i) * 0.0099);
    }

    for x in atanh_f64 {
        let got = f64_atanh(x);

        // Rust's std `f64::atanh` uses `0.5 * (2x / (1 - x)).ln_1p()`, which loses a
        // factor of 2 in `1 - x` at `(-1.0).next_up()`. Using odd symmetry on the
        // positive branch gives the exact IEEE reference for negative arguments too.
        let expected = if x.is_nan() {
            f64::NAN
        } else {
            x.abs().atanh().copysign(x)
        };

        assert_ulp_f64(got, expected, 6, "f64_atanh");

        if !x.is_nan() {
            assert_bits_f64(f64_atanh(-x), -got, "f64_atanh odd symmetry");
        }
    }

    assert_bits_f64(f64_atanh(-0.0), (-0.0_f64).atanh(), "f64_atanh(-0)");

    // f32 hyperbolic & inverse hyperbolic sweeps and specials.
    let mut hyp_f32 = Vec::new();
    hyp_f32.extend([
        f32::NAN,
        f32::NEG_INFINITY,
        f32::INFINITY,
        -f32::MAX,
        -90.0_f32,
        -89.4,
        -88.7,
        -10.0,
        -1.0,
        -f32::from_bits(1),
        -0.0,
        0.0,
        f32::from_bits(1),
        1.0,
        10.0,
        88.7,
        89.4,
        90.0,
        f32::MAX,
    ]);

    for x in log_spaced_f32(-30, 6, 120) {
        hyp_f32.push(x);
        hyp_f32.push(-x);
    }

    for x in hyp_f32 {
        assert_ulp_f32(f32_sinh(x), x.sinh(), 1, "f32_sinh");
        assert_ulp_f32(f32_cosh(x), x.cosh(), 1, "f32_cosh");
        assert_ulp_f32(f32_tanh(x), x.tanh(), 1, "f32_tanh");
        assert_ulp_f32(f32_asinh(x), x.asinh(), 1, "f32_asinh");
    }

    assert_bits_f32(f32_sinh(-0.0), (-0.0_f32).sinh(), "f32_sinh(-0)");
    assert_bits_f32(f32_tanh(-0.0), (-0.0_f32).tanh(), "f32_tanh(-0)");
    assert_bits_f32(f32_asinh(-0.0), (-0.0_f32).asinh(), "f32_asinh(-0)");

    for x in [
        f32::NAN,
        -1.0_f32,
        1.0_f32.next_down(),
        1.0,
        1.0_f32.next_up(),
        1.5,
        2.0,
        1e5,
        f32::MAX,
        f32::INFINITY,
    ] {
        assert_ulp_f32(f32_acosh(x), x.acosh(), 1, "f32_acosh");
    }

    for x in [
        f32::NAN,
        (-1.0_f32).next_down(),
        -1.0,
        (-1.0_f32).next_up(),
        -0.999_999,
        -0.5,
        -1e-6,
        -f32::from_bits(1),
        -0.0,
        0.0,
        f32::from_bits(1),
        1e-6,
        0.5,
        0.999_999,
        1.0_f32.next_down(),
        1.0,
        1.0_f32.next_up(),
    ] {
        let got = f32_atanh(x);
        let expected = if x.is_nan() {
            f32::NAN
        } else {
            x.abs().atanh().copysign(x)
        };

        assert_ulp_f32(got, expected, 1, "f32_atanh");
    }

    assert_bits_f32(f32_atanh(-0.0), (-0.0_f32).atanh(), "f32_atanh(-0)");

    // Ensure LN_2 identity sanity in hyperbolic extreme range.
    assert!((f64_asinh(f64::MAX) - (f64::MAX.ln() + LN_2)).abs() <= 1e-12);
}

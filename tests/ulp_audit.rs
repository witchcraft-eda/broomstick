//! Independent 100-digit oracle ULP audit for `broomstick::core`.
//!
//! Run under BOTH:
//! - `cargo test --test ulp_audit --no-default-features --features core`
//!   (directly audits the pure-Rust `no_std_math` implementations and `special`
//!   built on `no_std_math`)
//! - `cargo test --test ulp_audit --all-features`
//!   (audits `std` + `special` + `DoubleDouble` elementaries)

use std::collections::BTreeMap;

use broomstick::core::compensated::DoubleDouble;
use broomstick::core::{Elementary, Float, special};

const MATH_F64_ORACLE: &str = include_str!("oracles/math_f64.tsv");
const MATH_F32_ORACLE: &str = include_str!("oracles/math_f32.tsv");
const SPECIAL_F64_ORACLE: &str = include_str!("oracles/special_f64.tsv");
const SPECIAL_F32_ORACLE: &str = include_str!("oracles/special_f32.tsv");

fn ulp_distance_f64(actual: f64, expected: f64) -> u64 {
    if actual.is_nan() && expected.is_nan() {
        return 0;
    }

    if actual == expected {
        return 0;
    }

    if !actual.is_finite() || !expected.is_finite() {
        return u64::MAX;
    }

    // Handle sign flip across zero (e.g., tiny subnormals near ±0).
    let to_ordered = |x: f64| -> i128 {
        let bits = x.to_bits();

        if (bits >> 63) != 0 {
            -i128::from(bits & !(1_u64 << 63))
        } else {
            i128::from(bits)
        }
    };

    to_ordered(actual).abs_diff(to_ordered(expected)) as u64
}

fn ulp_distance_f32(actual: f32, expected: f32) -> u32 {
    if actual.is_nan() && expected.is_nan() {
        return 0;
    }

    if actual == expected {
        return 0;
    }

    if !actual.is_finite() || !expected.is_finite() {
        return u32::MAX;
    }

    let to_ordered = |x: f32| -> i64 {
        let bits = x.to_bits();

        if (bits >> 31) != 0 {
            -i64::from(bits & !(1_u32 << 31))
        } else {
            i64::from(bits)
        }
    };

    to_ordered(actual).abs_diff(to_ordered(expected)) as u32
}

fn eval_math_f64(func: &str, a: f64, b: f64) -> f64 {
    match func {
        "sin" => Elementary::sin(a),
        "cos" => Elementary::cos(a),
        "tan" => Elementary::tan(a),
        "asin" => Elementary::asin(a),
        "acos" => Elementary::acos(a),
        "atan" => Elementary::atan(a),
        "atan2" => Float::atan2(a, b),
        "sinh" => Elementary::sinh(a),
        "cosh" => Elementary::cosh(a),
        "tanh" => Elementary::tanh(a),
        "asinh" => Elementary::asinh(a),
        "acosh" => Elementary::acosh(a),
        "atanh" => Elementary::atanh(a),
        "exp" => Elementary::exp(a),
        "exp2" => Elementary::exp2(a),
        "exp_m1" => Elementary::exp_m1(a),
        "ln" => Elementary::ln(a),
        "ln_1p" => Elementary::ln_1p(a),
        "log2" => Elementary::log2(a),
        "log10" => Elementary::log10(a),
        "sqrt" => Elementary::sqrt(a),
        "cbrt" => Elementary::cbrt(a),
        "hypot" => Float::hypot(a, b),
        "powf" => Elementary::powf(a, b),
        other => panic!("unknown f64 math oracle function: {other}"),
    }
}

fn eval_math_f32(func: &str, a: f32, b: f32) -> f32 {
    match func {
        "sin" => Elementary::sin(a),
        "cos" => Elementary::cos(a),
        "tan" => Elementary::tan(a),
        "asin" => Elementary::asin(a),
        "acos" => Elementary::acos(a),
        "atan" => Elementary::atan(a),
        "atan2" => Float::atan2(a, b),
        "sinh" => Elementary::sinh(a),
        "cosh" => Elementary::cosh(a),
        "tanh" => Elementary::tanh(a),
        "asinh" => Elementary::asinh(a),
        "acosh" => Elementary::acosh(a),
        "atanh" => Elementary::atanh(a),
        "exp" => Elementary::exp(a),
        "exp2" => Elementary::exp2(a),
        "exp_m1" => Elementary::exp_m1(a),
        "ln" => Elementary::ln(a),
        "ln_1p" => Elementary::ln_1p(a),
        "log2" => Elementary::log2(a),
        "log10" => Elementary::log10(a),
        "sqrt" => Elementary::sqrt(a),
        "cbrt" => Elementary::cbrt(a),
        "hypot" => Float::hypot(a, b),
        "powf" => Elementary::powf(a, b),
        other => panic!("unknown f32 math oracle function: {other}"),
    }
}

fn eval_special_f64(func: &str, a: f64, b: f64) -> f64 {
    match func {
        "erf" => special::erf(a),
        "erfc" => special::erfc(a),
        "erfcx" => special::erfcx(a),
        "erfinv" => special::erfinv(a),
        "erfcinv" => special::erfcinv(a),
        "lgamma" => special::lgamma(a),
        "tgamma" => special::tgamma(a),
        "ln_beta" => special::ln_beta(a, b),
        "normal_cdf" => special::normal_cdf(a),
        "normal_inv_cdf" => special::normal_inv_cdf(a),
        other => panic!("unknown f64 special oracle function: {other}"),
    }
}

fn eval_special_f32(func: &str, a: f32, b: f32) -> f32 {
    match func {
        "erf" => special::erf(a),
        "erfc" => special::erfc(a),
        "erfcx" => special::erfcx(a),
        "erfinv" => special::erfinv(a),
        "erfcinv" => special::erfcinv(a),
        "lgamma" => special::lgamma(a),
        "tgamma" => special::tgamma(a),
        "ln_beta" => special::ln_beta(a, b),
        "normal_cdf" => special::normal_cdf(a),
        "normal_inv_cdf" => special::normal_inv_cdf(a),
        other => panic!("unknown f32 special oracle function: {other}"),
    }
}

fn max_allowed_math_f64_ulp(func: &str) -> u64 {
    match func {
        "sqrt" => 1,
        "cbrt" | "hypot" => 2,
        "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "atan2" => 3,
        "sinh" | "cosh" | "tanh" | "asinh" | "acosh" | "atanh" => 4,
        "exp" | "exp2" | "exp_m1" | "ln" | "ln_1p" | "log2" => 4,
        "log10" => 5,
        "powf" => 6,
        _ => 4,
    }
}

fn max_allowed_math_f32_ulp(func: &str) -> u32 {
    match func {
        "powf" => 2,
        _ => 1,
    }
}

fn max_allowed_special_f64_ulp(func: &str) -> u64 {
    match func {
        "erf" | "erfcx" | "erfinv" | "erfcinv" | "normal_inv_cdf" => 3,
        "erfc" | "normal_cdf" => 4,
        "lgamma" | "tgamma" | "ln_beta" => 6,
        _ => 4,
    }
}

fn max_allowed_special_f32_ulp(func: &str) -> u32 {
    match func {
        "lgamma" | "tgamma" | "ln_beta" => 2,
        _ => 1,
    }
}

#[test]
fn audit_math_f64_against_100_digit_oracle() {
    let mut worst: BTreeMap<&str, (u64, f64, f64, f64, f64)> = BTreeMap::new();
    let mut checked = 0_usize;

    for line in MATH_F64_ORACLE.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let parts: Vec<&str> = line.split('\t').collect();
        assert_eq!(parts.len(), 5, "malformed oracle row: {line}");

        let func = parts[0];
        let a = f64::from_bits(u64::from_str_radix(parts[2], 16).unwrap());
        let b = f64::from_bits(u64::from_str_radix(parts[3], 16).unwrap());
        let expected = f64::from_bits(u64::from_str_radix(parts[4], 16).unwrap());

        let actual = eval_math_f64(func, a, b);
        let ulp = ulp_distance_f64(actual, expected);
        let limit = max_allowed_math_f64_ulp(func);

        let entry = worst.entry(func).or_insert((0, a, b, actual, expected));
        if ulp > entry.0 {
            *entry = (ulp, a, b, actual, expected);
        }

        assert!(
            ulp <= limit,
            "f64 {func}({a:e}, {b:e}): got {actual:e} ({:#018x}), expected {expected:e} ({:#018x}), ulp={ulp} > {limit}",
            actual.to_bits(),
            expected.to_bits()
        );

        checked += 1;
    }

    assert!(
        checked >= 450,
        "expected >= 450 f64 math vectors, got {checked}"
    );

    for (func, (ulp, a, _, _, _)) in &worst {
        eprintln!("math_f64  {func:<8} max_ulp = {ulp:<3} (worst input = {a:e})");
    }
}

#[test]
fn audit_math_f32_against_100_digit_oracle() {
    let mut worst: BTreeMap<&str, (u32, f32, f32, f32, f32)> = BTreeMap::new();
    let mut checked = 0_usize;

    for line in MATH_F32_ORACLE.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let parts: Vec<&str> = line.split('\t').collect();
        assert_eq!(parts.len(), 5, "malformed oracle row: {line}");

        let func = parts[0];
        let a = f32::from_bits(u32::from_str_radix(parts[2], 16).unwrap());
        let b = f32::from_bits(u32::from_str_radix(parts[3], 16).unwrap());
        let expected = f32::from_bits(u32::from_str_radix(parts[4], 16).unwrap());

        let actual = eval_math_f32(func, a, b);
        let ulp = ulp_distance_f32(actual, expected);
        let limit = max_allowed_math_f32_ulp(func);

        let entry = worst.entry(func).or_insert((0, a, b, actual, expected));
        if ulp > entry.0 {
            *entry = (ulp, a, b, actual, expected);
        }

        assert!(
            ulp <= limit,
            "f32 {func}({a:e}, {b:e}): got {actual:e} ({:#010x}), expected {expected:e} ({:#010x}), ulp={ulp} > {limit}",
            actual.to_bits(),
            expected.to_bits()
        );

        checked += 1;
    }

    assert!(
        checked >= 400,
        "expected >= 400 f32 math vectors, got {checked}"
    );

    for (func, (ulp, a, _, _, _)) in &worst {
        eprintln!("math_f32  {func:<8} max_ulp = {ulp:<3} (worst input = {a:e})");
    }
}

#[test]
fn audit_special_f64_against_100_digit_oracle() {
    let mut worst: BTreeMap<&str, (u64, f64, f64, f64, f64)> = BTreeMap::new();
    let mut checked = 0_usize;

    for line in SPECIAL_F64_ORACLE.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let parts: Vec<&str> = line.split('\t').collect();
        assert_eq!(parts.len(), 5, "malformed oracle row: {line}");

        let func = parts[0];
        let a = f64::from_bits(u64::from_str_radix(parts[2], 16).unwrap());
        let b = f64::from_bits(u64::from_str_radix(parts[3], 16).unwrap());
        let expected = f64::from_bits(u64::from_str_radix(parts[4], 16).unwrap());

        let actual = eval_special_f64(func, a, b);
        let ulp = ulp_distance_f64(actual, expected);
        let limit = max_allowed_special_f64_ulp(func);

        let entry = worst.entry(func).or_insert((0, a, b, actual, expected));
        if ulp > entry.0 {
            *entry = (ulp, a, b, actual, expected);
        }

        assert!(
            ulp <= limit,
            "f64 special::{func}({a:e}, {b:e}): got {actual:e} ({:#018x}), expected {expected:e} ({:#018x}), ulp={ulp} > {limit}",
            actual.to_bits(),
            expected.to_bits()
        );

        checked += 1;
    }

    assert!(
        checked >= 120,
        "expected >= 120 f64 special vectors, got {checked}"
    );

    for (func, (ulp, a, _, _, _)) in &worst {
        eprintln!("spec_f64  {func:<14} max_ulp = {ulp:<3} (worst input = {a:e})");
    }
}

#[test]
fn audit_special_f32_against_100_digit_oracle() {
    let mut worst: BTreeMap<&str, (u32, f32, f32, f32, f32)> = BTreeMap::new();
    let mut checked = 0_usize;

    for line in SPECIAL_F32_ORACLE.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let parts: Vec<&str> = line.split('\t').collect();
        assert_eq!(parts.len(), 5, "malformed oracle row: {line}");

        let func = parts[0];
        let a = f32::from_bits(u32::from_str_radix(parts[2], 16).unwrap());
        let b = f32::from_bits(u32::from_str_radix(parts[3], 16).unwrap());
        let expected = f32::from_bits(u32::from_str_radix(parts[4], 16).unwrap());

        let actual = eval_special_f32(func, a, b);
        let ulp = ulp_distance_f32(actual, expected);
        let limit = max_allowed_special_f32_ulp(func);

        let entry = worst.entry(func).or_insert((0, a, b, actual, expected));
        if ulp > entry.0 {
            *entry = (ulp, a, b, actual, expected);
        }

        assert!(
            ulp <= limit,
            "f32 special::{func}({a:e}, {b:e}): got {actual:e} ({:#010x}), expected {expected:e} ({:#010x}), ulp={ulp} > {limit}",
            actual.to_bits(),
            expected.to_bits()
        );

        checked += 1;
    }

    assert!(
        checked >= 120,
        "expected >= 120 f32 special vectors, got {checked}"
    );

    for (func, (ulp, a, _, _, _)) in &worst {
        eprintln!("spec_f32  {func:<14} max_ulp = {ulp:<3} (worst input = {a:e})");
    }
}

#[test]
fn audit_double_double_elementaries_round_correctly_to_f64() {
    for line in MATH_F64_ORACLE.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let parts: Vec<&str> = line.split('\t').collect();
        let func = parts[0];
        let a = f64::from_bits(u64::from_str_radix(parts[2], 16).unwrap());
        let b = f64::from_bits(u64::from_str_radix(parts[3], 16).unwrap());
        let expected = f64::from_bits(u64::from_str_radix(parts[4], 16).unwrap());

        let dd_a = DoubleDouble::from(a);
        let dd_b = DoubleDouble::from(b);

        // Skip extreme Payne–Hanek arguments where DoubleDouble::sin_cos uses
        // 106-bit range reduction (documented for moderate arguments).
        if matches!(func, "sin" | "cos") && a.abs() > 1e12 {
            continue;
        }

        let actual = match func {
            "sqrt" => dd_a.sqrt().rounded(),
            "exp" => dd_a.exp().rounded(),
            "exp_m1" => dd_a.exp_m1().rounded(),
            "ln" => dd_a.ln().rounded(),
            "ln_1p" => dd_a.ln_1p().rounded(),
            "sin" => dd_a.sin().rounded(),
            "cos" => dd_a.cos().rounded(),
            "atan" => dd_a.atan().rounded(),
            "atan2" => dd_a.atan2(dd_b).rounded(),
            "hypot" => dd_a.hypot(dd_b).rounded(),
            _ => continue,
        };

        let ulp = ulp_distance_f64(actual, expected);

        assert!(
            ulp <= 1,
            "DoubleDouble::{func}({a:e}, {b:e}) rounded to {actual:e}, expected {expected:e} (ulp={ulp})"
        );
    }
}

#[cfg(feature = "simd")]
#[test]
fn audit_simd_elem_f64_against_100_digit_oracle() {
    use broomstick::simd::elem;

    let mut groups: BTreeMap<&str, Vec<(f64, f64)>> = BTreeMap::new();

    for line in MATH_F64_ORACLE.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let parts: Vec<&str> = line.split('\t').collect();
        let func = parts[0];

        if !matches!(
            func,
            "exp" | "exp_m1" | "ln" | "ln_1p" | "sin" | "cos" | "tanh" | "sqrt"
        ) {
            continue;
        }

        let a = f64::from_bits(u64::from_str_radix(parts[2], 16).unwrap());
        let expected = f64::from_bits(u64::from_str_radix(parts[4], 16).unwrap());

        groups.entry(func).or_default().push((a, expected));
    }

    for (func, pairs) in &groups {
        let inputs: Vec<f64> = pairs.iter().map(|&(a, _)| a).collect();
        let mut out = vec![0.0_f64; inputs.len()];
        let mut aux = vec![0.0_f64; inputs.len()];

        match *func {
            "exp" => elem::exp_into(&inputs, &mut out).unwrap(),
            "exp_m1" => elem::expm1_into(&inputs, &mut out).unwrap(),
            "ln" => elem::ln_into(&inputs, &mut out).unwrap(),
            "ln_1p" => elem::ln_1p_into(&inputs, &mut out).unwrap(),
            "sin" => elem::sin_cos_into(&inputs, &mut out, &mut aux).unwrap(),
            "cos" => elem::sin_cos_into(&inputs, &mut aux, &mut out).unwrap(),
            "tanh" => elem::tanh_into(&inputs, &mut out).unwrap(),
            "sqrt" => elem::sqrt_into(&inputs, &mut out).unwrap(),
            _ => unreachable!(),
        }

        let mut max_ulp = 0_u64;

        for (&(a, expected), &actual) in pairs.iter().zip(&out) {
            let ulp = ulp_distance_f64(actual, expected);
            max_ulp = max_ulp.max(ulp);

            // In pure no_std mode without libc, huge Payne–Hanek sin/cos inputs
            // (> 2^19) delegate to no_std_math which is verified <= 3 ULP.
            let limit = if !cfg!(feature = "std")
                && matches!(*func, "sin" | "cos")
                && a.abs() > 524_288.0
            {
                3
            } else {
                1
            };

            assert!(
                ulp <= limit,
                "simd::elem::{func} f64({a:e}): got {actual:e} ({:#018x}), expected {expected:e} ({:#018x}), ulp={ulp} > {limit}",
                actual.to_bits(),
                expected.to_bits()
            );
        }

        eprintln!("simd_elem_f64 {func:<8} max_ulp = {max_ulp}");
    }

    // Verify recip_sqrt, softplus, and limexp against 105-bit DoubleDouble references to <= 1 ULP.
    let pos_inputs: Vec<f64> = (1..=257)
        .map(|i| 10.0_f64.powf((i as f64 - 128.0) * 2.1) * (1.0 + (i as f64) * 1e-3))
        .collect();
    let mut rsqrt_out = vec![0.0_f64; pos_inputs.len()];
    elem::recip_sqrt_into(&pos_inputs, &mut rsqrt_out).unwrap();

    for (&x, &got) in pos_inputs.iter().zip(&rsqrt_out) {
        let exact = (DoubleDouble::from(1.0) / DoubleDouble::from(x).sqrt()).rounded();
        let ulp = ulp_distance_f64(got, exact);
        assert!(ulp <= 1, "recip_sqrt f64({x:e}): ulp={ulp}");
    }

    let sp_inputs: Vec<f64> = (-200..=200).map(|i| i as f64 * 0.25).collect();
    let mut sp_out = vec![0.0_f64; sp_inputs.len()];
    elem::softplus_into(&sp_inputs, &mut sp_out).unwrap();

    for (&x, &got) in sp_inputs.iter().zip(&sp_out) {
        let exact = if x > 37.0 {
            x
        } else if x < -37.0 {
            DoubleDouble::from(x).exp().rounded()
        } else {
            (DoubleDouble::from(1.0) + DoubleDouble::from(x).exp())
                .ln()
                .rounded()
        };
        let ulp = ulp_distance_f64(got, exact);
        assert!(ulp <= 1, "softplus f64({x:e}): ulp={ulp}");
    }

    let lim_inputs: Vec<f64> = (-100..=300).map(|i| i as f64 * 0.37).collect();
    let mut lim_out = vec![0.0_f64; lim_inputs.len()];
    let x_max = 40.0_f64;
    let em_dd = DoubleDouble::from(x_max).exp();
    elem::limexp_into(&lim_inputs, &mut lim_out, x_max).unwrap();

    for (&x, &got) in lim_inputs.iter().zip(&lim_out) {
        let exact = if x <= x_max {
            DoubleDouble::from(x).exp().rounded()
        } else {
            let d = DoubleDouble::from(x) - DoubleDouble::from(x_max);
            let tail = DoubleDouble::from(1.0)
                + d
                + DoubleDouble::from(0.5) * d * (d / (DoubleDouble::from(1.0) + d));
            (em_dd * tail).rounded()
        };
        let ulp = ulp_distance_f64(got, exact);
        assert!(ulp <= 1, "limexp f64({x:e}): ulp={ulp}");
    }
}

#[cfg(feature = "simd")]
#[test]
fn audit_simd_elem_f32_against_100_digit_oracle() {
    use broomstick::simd::elem;

    let mut groups: BTreeMap<&str, Vec<(f32, f32)>> = BTreeMap::new();

    for line in MATH_F32_ORACLE.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let parts: Vec<&str> = line.split('\t').collect();
        let func = parts[0];

        if !matches!(
            func,
            "exp" | "exp_m1" | "ln" | "ln_1p" | "sin" | "cos" | "tanh" | "sqrt"
        ) {
            continue;
        }

        let a = f32::from_bits(u32::from_str_radix(parts[2], 16).unwrap());
        let expected = f32::from_bits(u32::from_str_radix(parts[4], 16).unwrap());

        groups.entry(func).or_default().push((a, expected));
    }

    for (func, pairs) in &groups {
        let inputs: Vec<f32> = pairs.iter().map(|&(a, _)| a).collect();
        let mut out = vec![0.0_f32; inputs.len()];
        let mut aux = vec![0.0_f32; inputs.len()];

        match *func {
            "exp" => elem::exp_into(&inputs, &mut out).unwrap(),
            "exp_m1" => elem::expm1_into(&inputs, &mut out).unwrap(),
            "ln" => elem::ln_into(&inputs, &mut out).unwrap(),
            "ln_1p" => elem::ln_1p_into(&inputs, &mut out).unwrap(),
            "sin" => elem::sin_cos_into(&inputs, &mut out, &mut aux).unwrap(),
            "cos" => elem::sin_cos_into(&inputs, &mut aux, &mut out).unwrap(),
            "tanh" => elem::tanh_into(&inputs, &mut out).unwrap(),
            "sqrt" => elem::sqrt_into(&inputs, &mut out).unwrap(),
            _ => unreachable!(),
        }

        let mut max_ulp = 0_u32;

        for (&(a, expected), &actual) in pairs.iter().zip(&out) {
            let ulp = ulp_distance_f32(actual, expected);
            max_ulp = max_ulp.max(ulp);

            assert!(
                ulp <= 1,
                "simd::elem::{func} f32({a:e}): got {actual:e} ({:#010x}), expected {expected:e} ({:#010x}), ulp={ulp} > 1",
                actual.to_bits(),
                expected.to_bits()
            );
        }

        eprintln!("simd_elem_f32 {func:<8} max_ulp = {max_ulp}");
    }

    let pos_inputs: Vec<f32> = (1..=129)
        .map(|i| 10.0_f32.powf((i as f32 - 64.0) * 0.5) * (1.0 + (i as f32) * 1e-3))
        .collect();
    let mut rsqrt_out = vec![0.0_f32; pos_inputs.len()];
    elem::recip_sqrt_into(&pos_inputs, &mut rsqrt_out).unwrap();

    for (&x, &got) in pos_inputs.iter().zip(&rsqrt_out) {
        let exact = (1.0_f64 / f64::from(x).sqrt()) as f32;
        let ulp = ulp_distance_f32(got, exact);
        assert!(ulp <= 1, "recip_sqrt f32({x:e}): ulp={ulp}");
    }

    let sp_inputs: Vec<f32> = (-120..=120).map(|i| i as f32 * 0.25).collect();
    let mut sp_out = vec![0.0_f32; sp_inputs.len()];
    elem::softplus_into(&sp_inputs, &mut sp_out).unwrap();

    for (&x, &got) in sp_inputs.iter().zip(&sp_out) {
        let xd = f64::from(x);
        let exact = (xd.max(0.0) + (-xd.abs()).exp().ln_1p()) as f32;
        let ulp = ulp_distance_f32(got, exact);
        assert!(ulp <= 1, "softplus f32({x:e}): ulp={ulp}");
    }
}

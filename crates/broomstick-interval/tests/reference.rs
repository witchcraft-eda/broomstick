//! Reference oracle integration tests for certified interval elementary functions.

use broomstick_interval::Interval;

macro_rules! reference {
    ($module:ident, $f:ident, $bits:ty) => {
        mod $module {
            use super::*;

            fn decode(s: &str) -> $f {
                $f::from_bits(<$bits>::from_str_radix(s, 16).unwrap())
            }

            #[cfg(feature = "exact")]
            fn ulp_distance(a: $f, b: $f) -> $bits {
                assert!(
                    a.is_finite() && b.is_finite(),
                    "non-finite endpoint in ULP distance check: {a} vs {b}"
                );

                let sign_bit: $bits = 1 << (<$bits>::BITS - 1);
                let to_ordered = |x: $f| -> i128 {
                    let bits = x.to_bits();
                    let mag = i128::from(bits & !sign_bit);

                    if bits & sign_bit != 0 { -mag } else { mag }
                };

                to_ordered(a).abs_diff(to_ordered(b)) as $bits
            }

            #[cfg(feature = "exact")]
            fn assert_encloses_tightly(
                actual: Interval<$f>,
                reference: Interval<$f>,
                max_ulps: $bits,
                case: &str,
            ) {
                assert!(
                    reference.is_subset_of(actual),
                    "{case}: {reference:?} outside {actual:?}"
                );

                let (actual_lo, actual_hi) = actual.bounds().unwrap();
                let (ref_lo, ref_hi) = reference.bounds().unwrap();
                let lo_ulps = ulp_distance(actual_lo, ref_lo);
                let hi_ulps = ulp_distance(actual_hi, ref_hi);

                assert!(
                    lo_ulps <= max_ulps && hi_ulps <= max_ulps,
                    "{case}: enclosure too loose (lo_ulps={lo_ulps}, hi_ulps={hi_ulps}, max={max_ulps}): actual={actual:?}, ref={reference:?}"
                );
            }

            fn assert_bits(x: Interval<$f>, lo: &str, hi: &str, case: &str) {
                let (a, b) = x.bounds().unwrap();

                assert_eq!(
                    (a.to_bits(), b.to_bits()),
                    (decode(lo).to_bits(), decode(hi).to_bits()),
                    "{case}"
                );
            }

            #[test]
            fn exact_fraction_arithmetic_sqrt_and_midpoints() {
                for line in include_str!("fixtures/enclosure_reference.txt")
                    .lines()
                    .filter(|s| !s.starts_with('#'))
                {
                    let c: Vec<_> = line.split_whitespace().collect();

                    if c[0] != stringify!($bits).trim_start_matches('u') {
                        continue;
                    }

                    let a = Interval::point(decode(c[2])).unwrap();
                    let b = Interval::point(decode(c[3])).unwrap();

                    if c[1] == "midpoint" {
                        assert_eq!(
                            a.hull(b).midpoint().unwrap().to_bits(),
                            decode(c[4]).to_bits(),
                            "{line}"
                        );
                        continue;
                    }

                    let result = match c[1] {
                        "add" => a + b,
                        "sub" => a - b,
                        "mul" => a * b,
                        "div" => a.checked_div(b).unwrap(),
                        "sqrt" => a.sqrt().unwrap(),
                        _ => unreachable!(),
                    };

                    assert_bits(result, c[4], c[5], line);
                }
            }

            #[cfg(feature = "exact")]
            #[test]
            fn bounded_high_precision_trigonometry() {
                // Verified maximum ULP slack across all f32/f64 sin & cos fixtures: 0 ULPs
                // (exact outward rounding matching the 1200-digit directed Decimal oracle).
                const MAX_ULPS: $bits = 0;

                for line in include_str!("fixtures/enclosure_trig_reference.txt")
                    .lines()
                    .filter(|s| !s.starts_with('#'))
                {
                    let c: Vec<_> = line.split_whitespace().collect();

                    if c[0] != stringify!($bits).trim_start_matches('u') {
                        continue;
                    }

                    let x = Interval::point(decode(c[2])).unwrap();
                    let actual = if c[1] == "sin" { x.sin() } else { x.cos() };
                    let reference = Interval::from_bounds(decode(c[3]), decode(c[4])).unwrap();

                    assert_encloses_tightly(actual, reference, MAX_ULPS, line);
                }
            }

            #[cfg(feature = "exact")]
            #[test]
            fn bounded_high_precision_elementary_functions() {
                // Verified maximum ULP slack across all f32/f64 elementary fixtures
                // (exp, exp2, ln, log2, log10, tan, atan, asin, acos, sinh, cosh, tanh): 0 ULPs
                // (exact outward rounding matching the 1200-digit directed Decimal oracle).
                const MAX_ULPS: $bits = 0;

                for line in include_str!("fixtures/enclosure_elem_reference.txt")
                    .lines()
                    .filter(|s| !s.starts_with('#'))
                {
                    let c: Vec<_> = line.split_whitespace().collect();

                    if c[0] != stringify!($bits).trim_start_matches('u') {
                        continue;
                    }

                    let x = Interval::point(decode(c[2])).unwrap();
                    let actual = match c[1] {
                        "exp" => x.exp(),
                        "exp2" => x.exp2(),
                        "ln" => x.ln().unwrap(),
                        "log2" => x.log2().unwrap(),
                        "log10" => x.log10().unwrap(),
                        "tan" => x.tan().unwrap(),
                        "atan" => x.atan(),
                        "asin" => x.asin().unwrap(),
                        "acos" => x.acos().unwrap(),
                        "sinh" => x.sinh(),
                        "cosh" => x.cosh(),
                        "tanh" => x.tanh(),
                        _ => unreachable!(),
                    };
                    let reference = Interval::from_bounds(decode(c[3]), decode(c[4])).unwrap();

                    assert_encloses_tightly(actual, reference, MAX_ULPS, line);
                }
            }
        }
    };
}

reference!(single, f32, u32);
reference!(double, f64, u64);

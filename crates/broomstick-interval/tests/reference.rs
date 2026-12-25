use broomstick_interval::Interval;

macro_rules! reference {
    ($module:ident, $f:ident, $bits:ty) => {
        mod $module {
            use super::*;

            fn decode(s: &str) -> $f {
                $f::from_bits(<$bits>::from_str_radix(s, 16).unwrap())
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

                    assert!(
                        reference.is_subset_of(actual),
                        "{line}: {reference:?} outside {actual:?}"
                    );
                }
            }

            #[cfg(feature = "exact")]
            #[test]
            fn bounded_high_precision_elementary_functions() {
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

                    assert!(
                        reference.is_subset_of(actual),
                        "{line}: {reference:?} outside {actual:?}"
                    );
                }
            }
        }
    };
}

reference!(single, f32, u32);
reference!(double, f64, u64);

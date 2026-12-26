//! Integration tests for hardware-rounded batch interval kernels.

use broomstick_interval::{self as enclosure, Interval};

macro_rules! precision {
    ($module:ident, $f:ident, $u:ty) => {
        mod $module {
            use super::*;

            fn p(x: $f) -> Interval<$f> {
                Interval::point(x).unwrap()
            }

            fn same(a: Interval<$f>, b: Interval<$f>) {
                assert_eq!(
                    a.bounds().map(|(a, b)| (a.to_bits(), b.to_bits())),
                    b.bounds().map(|(a, b)| (a.to_bits(), b.to_bits()))
                );
            }

            #[test]
            fn all_regimes_match_scalar_semantics() {
                let cases = [
                    Interval::empty(),
                    Interval::entire(),
                    p(0.),
                    p(-0.),
                    p(1.),
                    p(-1.),
                    Interval::from_bounds(1.1, 1.9).unwrap(),
                    Interval::from_bounds(-1.9, 1.1).unwrap(),
                    Interval::from_bounds(-2.8, -2.2).unwrap(),
                    Interval::from_bounds(0., $f::INFINITY).unwrap(),
                    Interval::from_bounds($f::NEG_INFINITY, 0.).unwrap(),
                    Interval::from_bounds($f::from_bits(1), $f::MIN_POSITIVE).unwrap(),
                    Interval::from_bounds(-$f::MIN_POSITIVE, -$f::from_bits(1)).unwrap(),
                    Interval::from_bounds($f::MAX / 2., $f::MAX).unwrap(),
                    p(-$f::MAX),
                    Interval::from_bounds(1., $f::from_bits((1.0 as $f).to_bits() + 1)).unwrap(),
                ];

                let mut a = Vec::new();
                let mut b = Vec::new();

                for &x in &cases {
                    for &y in &cases {
                        a.push(x);
                        b.push(y);
                    }
                }

                let mut output = vec![Interval::empty(); a.len()];

                enclosure::add_into(&a, &b, &mut output).unwrap();
                for ((&a, &b), &r) in a.iter().zip(&b).zip(&output) {
                    same(r, a + b);
                }

                enclosure::sub_into(&a, &b, &mut output).unwrap();
                for ((&a, &b), &r) in a.iter().zip(&b).zip(&output) {
                    same(r, a - b);
                }

                enclosure::mul_into(&a, &b, &mut output).unwrap();
                for ((&a, &b), &r) in a.iter().zip(&b).zip(&output) {
                    same(r, a * b);
                }

                let (a, b): (Vec<_>, Vec<_>) = a
                    .into_iter()
                    .zip(b)
                    .filter(|(a, b)| a.checked_div(*b).is_ok())
                    .unzip();

                enclosure::checked_div_into(&a, &b, &mut output[..a.len()]).unwrap();
                for ((&a, &b), &r) in a.iter().zip(&b).zip(&output) {
                    same(r, a.checked_div(b).unwrap());
                }
            }

            #[test]
            fn independent_exact_reference_cases() {
                for op in ["add", "sub", "mul", "div"] {
                    let mut a = Vec::new();
                    let mut b = Vec::new();
                    let mut expected = Vec::new();

                    for line in include_str!("fixtures/enclosure_reference.txt")
                        .lines()
                        .filter(|s| !s.starts_with('#'))
                    {
                        let c: Vec<_> = line.split_whitespace().collect();

                        if c[0] != stringify!($u).trim_start_matches('u') || c[1] != op {
                            continue;
                        }

                        let decode = |s: &str| $f::from_bits(<$u>::from_str_radix(s, 16).unwrap());
                        a.push(p(decode(c[2])));
                        b.push(p(decode(c[3])));
                        expected.push(Interval::from_bounds(decode(c[4]), decode(c[5])).unwrap());
                    }

                    let mut output = vec![Interval::empty(); a.len()];

                    match op {
                        "add" => enclosure::add_into(&a, &b, &mut output).unwrap(),
                        "sub" => enclosure::sub_into(&a, &b, &mut output).unwrap(),
                        "mul" => enclosure::mul_into(&a, &b, &mut output).unwrap(),
                        "div" => enclosure::checked_div_into(&a, &b, &mut output).unwrap(),
                        _ => unreachable!(),
                    }

                    for (a, b) in output.into_iter().zip(expected) {
                        same(a, b);
                    }
                }
            }
        }
    };
}

precision!(single, f32, u32);
precision!(double, f64, u64);

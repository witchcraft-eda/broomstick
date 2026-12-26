//! Integration tests for exact endpoint and decimal interval conversions.

use broomstick_interval::conversion::{Endpoint, Rounding::*};

#[cfg(feature = "exact")]
#[test]
fn rational_endpoints_cover_wide_denominators_and_extreme_exponents() {
    for n in [1, u128::MAX / 2, u128::MAX] {
        for d in [1, u128::MAX >> 53, (u128::MAX >> 53) + 1, u128::MAX] {
            for sign in [false, true] {
                let round = |power, dir| {
                    Endpoint::<f64>::from_ratio(n, d, power, sign, dir)
                        .unwrap()
                        .to_float()
                };
                let lo = round(0, Down);
                let hi = round(0, Up);
                let exact = num_rational::BigRational::new(n.into(), d.into());
                let exact = if sign { -exact } else { exact };

                assert!(num_rational::BigRational::from_float(lo).unwrap() <= exact);
                assert!(num_rational::BigRational::from_float(hi).unwrap() >= exact);
                assert!(lo.to_bits().abs_diff(hi.to_bits()) <= 1);

                let (away, toward) = if sign { (Down, Up) } else { (Up, Down) };

                assert_eq!(round(i32::MAX, toward).abs(), f64::MAX);
                assert!(round(i32::MAX, away).is_infinite());
                assert_eq!(round(i32::MIN, toward).abs(), 0.);
                assert_eq!(round(i32::MIN, away).abs().to_bits(), 1);
            }
        }
    }
}

#[test]
fn endpoint_ordering_preserves_ieee_comparisons() {
    let values = [
        f32::NEG_INFINITY,
        -1.,
        -0.,
        0.,
        f32::from_bits(1),
        1.,
        f32::INFINITY,
        f32::NAN,
    ];

    for a in values {
        for b in values {
            let (x, y) = (Endpoint::from_float(a), Endpoint::from_float(b));

            assert_eq!(x.partial_cmp(&y), a.partial_cmp(&b));
            assert_eq!(x == y, a == b);
        }
    }
}

#[test]
fn invalid_endpoint_operations_return_domain_errors() {
    use broomstick_interval::EnclosureError::{DivisionByZero, Indeterminate, NaN};

    let infinity = Endpoint::from_float(f64::INFINITY);
    let nan = Endpoint::from_float(f64::NAN);
    let zero = Endpoint::ZERO;

    for dir in [Down, Up] {
        assert_eq!(
            Endpoint::<f64>::from_ratio(0, 0, 0, false, dir),
            Err(DivisionByZero)
        );
        assert_eq!(infinity.div_round(zero, dir), Err(DivisionByZero));
        assert_eq!(zero.div_round(-zero, dir), Err(DivisionByZero));
        assert_eq!(infinity.div_round(-infinity, dir), Err(Indeterminate));
        assert_eq!(infinity.add_round(-infinity, dir), Err(Indeterminate));
        assert_eq!(infinity.add_round(infinity, dir), Ok(infinity));
        assert_eq!(infinity.mul_round(zero, dir), Ok(zero));
        assert_eq!(zero.add_round(nan, dir), Err(NaN));
        assert_eq!(nan.mul_round(zero, dir), Err(NaN));
        assert_eq!(nan.div_round(zero, dir), Err(NaN));
    }
}

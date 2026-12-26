//! Integration tests for outward-rounded interval arithmetic operations.

use std::collections::HashSet;

use broomstick_interval::{
    BatchError, EnclosureError, Error, Interval, Split, checked_div_into, dot,
};

#[cfg(feature = "exact")]
#[test]
fn exact_decimal_limits_preserve_order_before_rounding() {
    let x = Interval::<f64>::parse_bounds("0.1", "1e-1").unwrap();
    let (a, b) = x.bounds().unwrap();

    assert_eq!(a.to_bits() + 1, b.to_bits());
    assert_eq!(b, 0.1);
    assert_eq!(
        x.decimal_bounds(2),
        Some(("0.09".to_owned(), "0.11".to_owned()))
    );
    assert_eq!(
        Interval::<f32>::parse_bounds("1.00000000001", "1"),
        Err(EnclosureError::ReversedBounds)
    );
    assert_eq!(
        Interval::<f32>::parse_bounds("0", "1e99999"),
        Err(EnclosureError::InvalidDecimal)
    );
}

#[test]
fn square_and_domains() {
    let x = Interval::from_bounds(-2f32, 1.).unwrap();

    assert_eq!(x.square().bounds(), Some((-0., 4.)));
    assert_eq!(x.sqrt(), Err(EnclosureError::OutsideDomain));
    assert!(x.square().sqrt().unwrap().contains(2.));
    #[cfg(feature = "exact")]
    {
        assert!(Interval::<f64>::entire().cos().contains(-1.));
        assert!(Interval::<f32>::ZERO.sin().contains(0.));
    }
    assert_eq!(
        Interval::<f64>::empty().checked_div(Interval::ZERO),
        Ok(Interval::empty())
    );
}

#[test]
fn metrics_assign_ops_try_from_display_powi_hypot_and_div_split() {
    let mut x = Interval::try_from(2.0_f64).unwrap();
    x += Interval::from_bounds(-5.0, 1.0).unwrap();
    assert_eq!(x, Interval::from_bounds(-3.0, 3.0).unwrap());

    x -= Interval::ONE;
    assert_eq!(x, Interval::from_bounds(-4.0, 2.0).unwrap());

    x *= Interval::try_from(2.0).unwrap();
    assert_eq!(x, Interval::from_bounds(-8.0, 4.0).unwrap());

    assert!(Interval::try_from(f64::NAN).is_err());
    assert!(Interval::try_from(f64::INFINITY).is_err());

    assert_eq!(format!("{x}"), "[-8, 4]");
    assert_eq!(format!("{}", Interval::<f64>::empty()), "empty");

    assert_eq!(x.abs(), Interval::from_bounds(0.0, 8.0).unwrap());
    assert_eq!(x.mignitude(), Some(0.0));
    assert_eq!(x.magnitude(), Some(8.0));
    assert_eq!(x.radius(), Some(6.0));
    assert_eq!(
        Interval::from_bounds(-f64::MAX, f64::MAX).unwrap().radius(),
        Some(f64::MAX)
    );

    let y = Interval::from_bounds(2.0_f64, 5.0).unwrap();

    assert_eq!(y.mignitude(), Some(2.0));
    assert_eq!(y.magnitude(), Some(5.0));
    assert_eq!(x.min(y), Interval::from_bounds(-8.0, 4.0).unwrap());
    assert_eq!(x.max(y), Interval::from_bounds(2.0, 5.0).unwrap());
    assert_eq!(
        y.recip().unwrap(),
        Interval::from_bounds(0.2_f64.next_down(), 0.5).unwrap()
    );
    assert_eq!(x.recip(), Err(EnclosureError::DivisionByZero));
    assert_eq!(
        Interval::point(3.0_f64)
            .unwrap()
            .mul_add(Interval::point(4.0).unwrap(), Interval::point(5.0).unwrap()),
        Interval::point(17.0).unwrap()
    );

    // Integer powers (even straddling zero, odd, zero, negative).
    assert_eq!(x.powi(0), Ok(Interval::ONE));
    assert_eq!(x.powi(2), Ok(Interval::from_bounds(0.0, 64.0).unwrap()));
    assert_eq!(x.powi(3), Ok(Interval::from_bounds(-512.0, 64.0).unwrap()));
    assert_eq!(x.powi(-2), Err(EnclosureError::DivisionByZero));
    assert_eq!(
        Interval::from_bounds(2.0_f64, 4.0).unwrap().powi(-2),
        Ok(Interval::from_bounds(0.0625, 0.25).unwrap())
    );

    // Overflow-safe hypot.
    let h = Interval::point(3.0_f64)
        .unwrap()
        .hypot(Interval::point(-4.0).unwrap());

    assert!(h.contains(5.0));

    let huge = Interval::point(f64::MAX).unwrap().hypot(Interval::ZERO);

    assert_eq!(huge, Interval::point(f64::MAX).unwrap());

    let tiny = f64::from_bits(1);

    assert!(
        Interval::point(tiny)
            .unwrap()
            .hypot(Interval::point(tiny).unwrap())
            .contains(tiny * 2.0_f64.sqrt())
    );

    // Extended IEEE 1788 division div_split.
    let a = Interval::from_bounds(2.0_f64, 4.0).unwrap();
    let b = Interval::from_bounds(-1.0_f64, 2.0).unwrap();

    assert_eq!(
        a.div_split(b),
        Split::Two(
            Interval::from_bounds(f64::NEG_INFINITY, -2.0).unwrap(),
            Interval::from_bounds(1.0, f64::INFINITY).unwrap(),
        )
    );
    assert_eq!(
        (-a).div_split(b),
        Split::Two(
            Interval::from_bounds(f64::NEG_INFINITY, -1.0).unwrap(),
            Interval::from_bounds(2.0, f64::INFINITY).unwrap(),
        )
    );
    assert_eq!(a.div_split(Interval::ZERO), Split::Empty);
    assert_eq!(x.div_split(Interval::ZERO), Split::One(Interval::entire()));
    assert_eq!(
        a.div_split(Interval::from_bounds(0.0, 2.0).unwrap()),
        Split::One(Interval::from_bounds(1.0, f64::INFINITY).unwrap())
    );
}

#[cfg(feature = "exact")]
#[test]
fn elementary_functions_enclose_values_and_reject_invalid_domains() {
    // exp
    for x in [-700.0_f64, -10.0, -1e-12, 0.0, 1e-12, 1.0, 10.0, 700.0] {
        let e = Interval::point(x).unwrap().exp();
        let (lo, hi) = e.bounds().unwrap();

        assert!(e.contains(x.exp()), "exp({x}) = {} not in {e}", x.exp());
        assert!(
            lo.to_bits().abs_diff(hi.to_bits()) <= 2,
            "wide exp({x}): {e}"
        );
    }

    assert_eq!(Interval::point(0.0_f64).unwrap().exp(), Interval::ONE);
    assert_eq!(
        Interval::from_bounds(f64::NEG_INFINITY, 0.0).unwrap().exp(),
        Interval::from_bounds(0.0, 1.0).unwrap()
    );
    assert_eq!(
        Interval::point(1000.0_f64).unwrap().exp().upper(),
        Some(f64::INFINITY)
    );

    // ln
    for x in [
        f64::from_bits(1),
        1e-100,
        0.5,
        1.0 - 1e-12,
        1.0,
        1.0 + 1e-12,
        2.0,
        1e100,
        f64::MAX,
    ] {
        let l = Interval::point(x).unwrap().ln().unwrap();
        let (lo, hi) = l.bounds().unwrap();

        assert!(l.contains(x.ln()), "ln({x}) = {} not in {l}", x.ln());
        assert!(
            lo == hi || lo.to_bits().abs_diff(hi.to_bits()) <= 2,
            "wide ln({x}): {l}"
        );
    }

    assert_eq!(Interval::point(1.0_f64).unwrap().ln(), Ok(Interval::ZERO));
    assert_eq!(
        Interval::<f64>::ZERO.ln(),
        Err(EnclosureError::OutsideDomain)
    );
    assert_eq!(
        Interval::from_bounds(-1.0_f64, 2.0).unwrap().ln(),
        Err(EnclosureError::OutsideDomain)
    );

    // tan
    for x in [-1.5_f64, -0.5, -1e-12, 0.0, 1e-12, 0.75, 1.5, 3.0] {
        let t = Interval::point(x).unwrap().tan().unwrap();
        let (lo, hi) = t.bounds().unwrap();

        assert!(t.contains(x.tan()), "tan({x}) = {} not in {t}", x.tan());
        assert!(
            lo == hi || lo.to_bits().abs_diff(hi.to_bits()) <= 2,
            "wide tan({x}): {t}"
        );
    }

    assert_eq!(
        Interval::from_bounds(1.5_f64, 1.6).unwrap().tan(),
        Err(EnclosureError::OutsideDomain)
    );
    assert_eq!(
        Interval::<f64>::entire().tan(),
        Err(EnclosureError::OutsideDomain)
    );

    // atan
    for x in [
        -f64::MAX,
        -1e20,
        -2.0,
        -0.6,
        -0.1,
        -1e-12,
        0.0,
        1e-12,
        0.1,
        0.6,
        0.9,
        1.0,
        2.0,
        1e20,
        f64::MAX,
    ] {
        let a = Interval::point(x).unwrap().atan();
        let (lo, hi) = a.bounds().unwrap();

        assert!(a.contains(x.atan()), "atan({x}) = {} not in {a}", x.atan());
        assert!(
            lo == hi || lo.to_bits().abs_diff(hi.to_bits()) <= 2,
            "wide atan({x}): {a}"
        );
    }

    let entire_atan = Interval::<f64>::entire().atan();

    assert!(entire_atan.contains(std::f64::consts::FRAC_PI_2));
    assert!(entire_atan.contains(-std::f64::consts::FRAC_PI_2));

    // Also verify f32 precision across all four.
    let p32 = Interval::point(0.5_f32).unwrap();

    assert!(p32.exp().contains(0.5_f32.exp()));
    assert!(p32.ln().unwrap().contains(0.5_f32.ln()));
    assert!(p32.tan().unwrap().contains(0.5_f32.tan()));
    assert!(p32.atan().contains(0.5_f32.atan()));
}

#[cfg(feature = "serde")]
#[test]
fn serde_round_trips_and_validates_bounds() {
    let iv = Interval::from_bounds(-1.5_f64, 2.25).unwrap();
    let json = serde_json::to_string(&iv).unwrap();

    assert_eq!(serde_json::from_str::<Interval<f64>>(&json).unwrap(), iv);

    let empty = Interval::<f64>::empty();
    let empty_json = serde_json::to_string(&empty).unwrap();

    assert_eq!(empty_json, "null");
    assert_eq!(
        serde_json::from_str::<Interval<f64>>(&empty_json).unwrap(),
        empty
    );

    // Reversed bounds must be rejected on deserialization.
    assert!(serde_json::from_str::<Interval<f64>>("[3.0, 1.0]").is_err());
}

#[test]
fn preflight_prevents_partial_writes() {
    let x = Interval::<f64>::point(2.).unwrap();
    let a = [x, x];
    let mut out = a;

    assert!(matches!(
        checked_div_into(&a, &[x, Interval::ZERO], &mut out),
        Err(BatchError::Element {
            index: 1,
            source: EnclosureError::DivisionByZero
        })
    ));
    assert_eq!(a, out);
    assert_eq!(dot(&a, &a).unwrap(), Interval::point(8.).unwrap());
}

#[test]
fn error_alias_eq_hash_and_iterator_sum_ergonomics() {
    let err: Error = Interval::<f64>::point(f64::NAN).unwrap_err();

    assert_eq!(err, EnclosureError::NaN);

    let pos_zero = Interval::point(0.0_f64).unwrap();
    let neg_zero = Interval::point(-0.0_f64).unwrap();
    let mut set = HashSet::new();

    assert!(set.insert(pos_zero));
    assert!(!set.insert(neg_zero));
    assert!(set.insert(Interval::empty()));
    assert!(set.insert(Interval::entire()));
    assert_eq!(set.len(), 3);

    let mut split_set = HashSet::new();

    assert!(split_set.insert(Split::Empty));
    assert!(split_set.insert(Split::One(pos_zero)));
    assert!(!split_set.insert(Split::One(neg_zero)));
    assert_eq!(split_set.len(), 2);

    let items = [
        Interval::point(1.0_f64).unwrap(),
        Interval::from_bounds(2.0, 3.0).unwrap(),
        Interval::point(4.0).unwrap(),
    ];

    assert_eq!(
        items.iter().sum::<Interval<f64>>(),
        Interval::from_bounds(7.0, 8.0).unwrap()
    );
    assert_eq!(
        items.into_iter().sum::<Interval<f64>>(),
        Interval::from_bounds(7.0, 8.0).unwrap()
    );
    assert_eq!(
        core::iter::empty::<Interval<f32>>().sum::<Interval<f32>>(),
        Interval::ZERO
    );
}

use broomstick_interval::{BatchError, EnclosureError, Interval, checked_div_into, dot};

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
    assert!(Interval::<f64>::entire().cos().contains(-1.));
    assert!(Interval::<f32>::ZERO.sin().contains(0.));
    assert_eq!(
        Interval::<f64>::empty().checked_div(Interval::ZERO),
        Ok(Interval::empty())
    );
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

use broomstick_complex::Complex;
use broomstick_sum::scaled_dot_with_norms;

#[test]
fn complex_dot_ratio_preserves_both_finite_components() {
    let one = Complex::new(1f64, 0.);
    let z = Complex::new(f64::MAX, f64::MAX);
    let unit = scaled_dot_with_norms(&[one], &[one]).unwrap().0;
    let dot = scaled_dot_with_norms(&[one], &[z]).unwrap().0;

    assert_eq!(dot.ratio(unit), z);
}

#[test]
fn identical_complex_factors_cancel_in_scaled_dot_ratios() {
    let one = Complex::new(1f64, 0.);
    let z = Complex::new(f64::MAX, f64::MAX);
    let unit = scaled_dot_with_norms(&[one], &[one]).unwrap().0;

    assert_eq!(unit.times(z).ratio(unit.times(z)), one);
}

#[test]
fn scaled_complex_ratios_are_invariant_under_a_common_factor() {
    let a = Complex::new(1f64, -2.);
    let b = Complex::new(2f64, 1.);
    let one = Complex::new(1f64, 0.);
    let dot = |x| scaled_dot_with_norms(&[one], &[x]).unwrap().0;

    for x in [
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        0.5,
        1.,
        1e200,
        f64::MAX,
    ] {
        for z in [
            Complex::new(x, 0.),
            Complex::new(-x, x),
            Complex::new(0., -x),
        ] {
            let result = dot(a).times(z).ratio(dot(b).times(z));
            assert_eq!(result, Complex::new(0., -1.), "{z:?}");
        }
    }
}

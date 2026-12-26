//! Integration tests for scaled complex dot products and norm estimation.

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

#[test]
fn complex_scaled_dot_with_norms_tracks_modulus_across_real_and_complex_entries() {
    let cases = [
        (
            [Complex::new(10.0_f64, 0.0), Complex::new(3.0, 4.0)],
            [Complex::new(1.0, 0.0), Complex::new(0.0, 2.0)],
            (10.0, 2.0),
        ),
        (
            [Complex::new(3.0_f64, 4.0), Complex::new(10.0, 0.0)],
            [Complex::new(0.0, 2.0), Complex::new(1.0, 0.0)],
            (10.0, 2.0),
        ),
        (
            [Complex::new(1.0_f64, 0.0), Complex::new(3.0, 4.0)],
            [Complex::new(5.0, 12.0), Complex::new(2.0, 0.0)],
            (5.0, 13.0),
        ),
    ];

    for (a, b, (expected_sa, expected_sb)) in cases {
        let (dot, sa, sb) = scaled_dot_with_norms(&a, &b).unwrap();

        assert_eq!((sa, sb), (expected_sa, expected_sb));
        assert!(dot.is_finite());
    }
}

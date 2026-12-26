//! Integration tests for sampled curve, power-law, and RMS quadrature.

use broomstick_interpolation::{Axis, Boundary, Curve, Interpolation};
use broomstick_quadrature::{
    cumulative_trapezoid, integrate_curve, integrated_rms, power_law, trapezoid,
};

fn linear_integrals(x: Vec<f64>, y: Vec<f64>) {
    let expected = trapezoid(&x, &y).unwrap();
    let c = Curve::new(Axis::new(x, Boundary::Reject), y, Interpolation::Linear).unwrap();

    assert_eq!(integrate_curve(&c), Ok(expected));
}

#[test]
fn half_subnormal_height_over_a_large_width() {
    linear_integrals(vec![0., 1e308], vec![0., f64::from_bits(1)]);
}

#[test]
fn overflowing_segment_areas_cancel() {
    linear_integrals(vec![0., 2., 4., 6.], vec![1e308, 1e308, -1e308, -1e308]);
}

#[test]
fn integration_of_an_affine_curve_is_independent_of_knot_spacing() {
    for power in [-800, -100, 0, 100, 800] {
        let h = 2f64.powi(power);

        for kind in [Interpolation::Linear, Interpolation::MonotoneCubic] {
            let x = vec![0., h, 3. * h, 8. * h];
            let y = vec![-3., -2., 0., 5.];
            let curve = Curve::new(Axis::new(x, Boundary::Reject), y, kind).unwrap();
            let area = integrate_curve(&curve).unwrap();

            assert!((area / h - 8.).abs() < 1e-14);
        }
    }
}

#[test]
fn trapezoid_retains_cancellation_residual() {
    assert_eq!(trapezoid(&[0., 1., 2.], &[1e16, 1., -1e16]), Ok(1.));
}

#[test]
fn cumulative_trapezoid_keeps_the_correction_between_steps() {
    let area = cumulative_trapezoid(&[0., 1., 2.], &[1e16, 1., -1e16]).unwrap();
    assert_eq!(area[2], 1.);
}

#[test]
fn linear_curve_integral_retains_cancellation_residual() {
    let axis = Axis::new(vec![0., 1., 2.], Boundary::Reject);
    let curve = Curve::new(axis, vec![1e16, 1., -1e16], Interpolation::Linear).unwrap();
    assert_eq!(integrate_curve(&curve), Ok(1.));
}

#[test]
fn constant_power_law_on_a_unit_interval() {
    assert_eq!(power_law(&[2., 3.], &[f64::MAX; 2]), Ok(f64::MAX));
}

#[test]
fn constant_amplitude_over_a_unit_bandwidth() {
    assert_eq!(integrated_rms(&[2., 3.], &[f64::MAX; 2]), Ok(f64::MAX));
}

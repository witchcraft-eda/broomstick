//! Check the public paths and type identity with each component enabled alone.

#[cfg(feature = "core")]
#[test]
fn scalar_traits_and_types_are_available_at_the_root() {
    fn square<T: broomstick::Float>(x: T) -> T {
        x * x
    }

    let x: broomstick_core::Scaled<f64> = broomstick::core::Scaled::new(3.);
    let x: broomstick::Scaled<f64> = x;

    assert_eq!(square(x.rounded()), 9.);
}

#[cfg(feature = "sum")]
#[test]
fn compensated_sum() {
    let mut total = broomstick::sum::Accumulator::new();

    for x in [1e20_f64, 1., -1e20] {
        total.add(x);
    }

    assert_eq!(total.total(), 1.);
}

#[cfg(feature = "complex")]
#[test]
fn complex_numbers_use_the_same_accumulator() {
    let z: broomstick_complex::Complex64 = broomstick::complex::Complex::new(1., -2.);
    let mut total = broomstick::sum::Accumulator::<broomstick::Complex64>::new();
    total.add(z);

    assert_eq!(total.total(), broomstick::Complex::new(1., -2.));
}

#[cfg(feature = "views")]
#[test]
fn borrowed_matrix() {
    let values = [1., 2.];
    let row: broomstick_views::MatrixView<'_, _> =
        broomstick::views::MatrixView::from_row_major(&values, 1, 2).unwrap();

    assert_eq!(row[(0, 1)], 2.);
}

#[cfg(feature = "interpolation")]
#[test]
fn interpolate_a_curve() {
    use broomstick::interpolation::{Axis, Boundary, Curve, Interpolation};

    let axis = Axis::new(vec![0., 1.], Boundary::Reject);
    let curve: broomstick_interpolation::Curve =
        Curve::new(axis, vec![1., 3.], Interpolation::Linear).unwrap();

    assert_eq!(curve.sample(0.5), Ok(2.));
}

#[cfg(feature = "quadrature")]
#[test]
fn integrate_the_reexported_curve() {
    use broomstick::interpolation::{Axis, Boundary, Curve, Interpolation};

    let axis = Axis::new(vec![0., 1.], Boundary::Reject);
    let curve = Curve::new(axis, vec![1., 3.], Interpolation::Linear).unwrap();

    assert_eq!(broomstick::quadrature::integrate_curve(&curve), Ok(2.));
}

#[cfg(feature = "interval")]
#[test]
fn interval_and_views_work_together() {
    let one: broomstick_interval::Interval<f32> = broomstick::Interval::point(1.).unwrap();
    let mut output = [broomstick::Interval::ZERO];

    broomstick::interval::gemm(
        broomstick::views::MatrixView::from_row_major(&[one], 1, 1).unwrap(),
        broomstick::views::MatrixView::from_row_major(&[one], 1, 1).unwrap(),
        broomstick::views::MatrixViewMut::from_row_major(&mut output, 1, 1).unwrap(),
    )
    .unwrap();

    assert_eq!(output, [one]);
}

#[cfg(feature = "roots")]
#[test]
fn root_search() {
    let result: broomstick_roots::Report<f64> =
        broomstick::roots::brent(0., 2., |x| x - 1.).unwrap();

    assert_eq!(result.root, 1.);
}

#[cfg(feature = "simd")]
#[test]
fn slice_transform() {
    let mut output = [0.; 2];
    broomstick::simd::scale_into(&[1., 2.], &mut output, 3.).unwrap();

    assert_eq!(output, [3., 6.]);
}

#[cfg(feature = "simd")]
#[test]
fn unequal_lengths_have_one_error_across_dot_products() {
    use broomstick::{simd, sum};

    let a = [1.0_f64, 2.0];
    let b = [3.0];
    let error = sum::LengthMismatch {
        expected: 2,
        actual: 1,
    };

    assert_eq!(sum::adaptive_dot(&a, &b), Err(error));
    assert_eq!(sum::scaled_dot_with_norms(&a, &b).unwrap_err(), error);
    assert_eq!(simd::dot_blocked_neumaier(&a, &b), Err(error));
    assert_eq!(sum::adaptive_dot::<f64>(&[], &[]), Ok(0.0));
}

#[cfg(feature = "interval")]
#[test]
fn nested_errors_preserve_the_original_layout_failure() {
    use std::error::Error;

    use broomstick::{
        interval::BatchError,
        views::{LayoutError, ShapeError},
    };

    let cause = LayoutError::ViewOutOfBounds {
        required: 6,
        actual: 4,
    };
    let error = BatchError::from(ShapeError::from(cause.clone()));
    let shape = error.source().unwrap();

    assert!(shape.is::<ShapeError>());
    assert_eq!(
        shape.source().unwrap().downcast_ref::<LayoutError>(),
        Some(&cause)
    );
    assert!(
        error
            .to_string()
            .contains("requires storage length 6, got 4")
    );
}

#[cfg(feature = "sum")]
#[test]
fn slice_reductions_and_explicit_policy() {
    use broomstick::sum::{Accumulator, LengthMismatch, WideNeumaier, dot, norm, sum};

    let values = [1e16_f64, 1., -1e16];

    assert_eq!(sum(&values), 1.);
    assert_eq!(sum::<f64>(&[]), 0.);
    assert_eq!(dot(&values, &[1.; 3]), Ok(1.));
    assert_eq!(
        dot(&values, &[1.]),
        Err(LengthMismatch {
            expected: 3,
            actual: 1
        })
    );
    assert_eq!(norm(&[3_f32, 4.]), 5.);
    assert_eq!(norm(&[f64::MAX]), f64::MAX);
    assert_eq!(norm::<f64>(&[]), 0.);

    let mut total = Accumulator::with_algorithm(WideNeumaier);

    for value in [f32::MAX, f32::MAX, -f32::MAX] {
        total.add(value);
    }

    assert_eq!(total.total(), f32::MAX);
}

#[cfg(feature = "complex")]
#[test]
fn complex_dot_conjugates_the_left_argument() {
    use broomstick::{
        Complex64,
        sum::{dot, norm, sum},
    };

    let z = Complex64::new(3., 4.);

    assert_eq!(dot(&[z], &[Complex64::ONE]), Ok(z.conj()));
    assert_eq!(norm(&[z]), 5.);
    assert_eq!(sum(&[z, -z]), Complex64::ZERO);
}

#[cfg(feature = "differentiation")]
#[test]
fn differentiate_a_curve() {
    use broomstick::prelude::{Dual, HyperDual, Jet};

    let slope = broomstick::differentiation::central(|x| x * x, 3.0, 0.5).unwrap();
    let (v, d1, d2) = broomstick::differentiation::second_derivative(|x| x * x * x, 2.0_f64);

    assert_eq!(slope, 6.0);
    assert_eq!((v, d1, d2), (8.0, 12.0, 12.0));
    assert_eq!(Dual::<f64>::variable(2.0).value(), 2.0);
    assert_eq!(Jet::<f64, 1>::variable(2.0, 0).value(), 2.0);
    assert_eq!(HyperDual::variable(2.0_f64).value(), 2.0);
}

#[cfg(all(feature = "core", feature = "serde"))]
#[test]
fn root_serde_feature_enables_core_serialization() {
    use broomstick::prelude::{DoubleDouble, Scaled};

    let dd = DoubleDouble::from(1.25) + DoubleDouble::from(1e-18);
    let back: DoubleDouble = serde_json::from_str(&serde_json::to_string(&dd).unwrap()).unwrap();

    assert_eq!(back, dd);

    let s = Scaled::new(3.5_f64);
    let s_back: Scaled<f64> = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();

    assert_eq!(s_back.rounded(), 3.5);
}

#[cfg(all(feature = "sum", feature = "serde"))]
#[test]
fn root_serde_feature_enables_sum_serialization() {
    use broomstick::sum::OnlineStats;

    let stats: OnlineStats<f64> = [1.0, 2.0, 3.0, 4.0].into_iter().collect();
    let back: OnlineStats<f64> =
        serde_json::from_str(&serde_json::to_string(&stats).unwrap()).unwrap();

    assert_eq!(back.count(), 4);
    assert_eq!(back.mean(), stats.mean());
}

#[cfg(all(feature = "views", feature = "alloc", feature = "serde"))]
#[test]
fn root_serde_feature_enables_views_serialization() {
    use broomstick::views::{MatrixLayout, MatrixStorage};

    let layout = MatrixLayout::packed_row_major(2, 2).unwrap();
    let storage = MatrixStorage::new(layout, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    let back: MatrixStorage<f64> =
        serde_json::from_str(&serde_json::to_string(&storage).unwrap()).unwrap();

    assert_eq!(back.view()[(1, 0)], 3.0);
}

#[cfg(all(feature = "interpolation", feature = "serde"))]
#[test]
fn root_serde_feature_enables_interpolation_serialization() {
    use broomstick::interpolation::{Axis, Boundary, Curve, Interpolation};

    let curve = Curve::new(
        Axis::new(vec![0.0, 1.0, 2.0], Boundary::Clamp),
        vec![0.0, 1.0, 4.0],
        Interpolation::MonotoneCubic,
    )
    .unwrap();
    let back: Curve = serde_json::from_str(&serde_json::to_string(&curve).unwrap()).unwrap();

    assert_eq!(back.sample(1.5), curve.sample(1.5));
}

#[cfg(feature = "core")]
#[test]
fn prelude_exports_core_traits_and_types() {
    use broomstick::prelude::*;

    fn hypot_like<T: Float>(a: T, b: T) -> T {
        (a * a + b * b).sqrt()
    }

    assert_eq!(hypot_like(3.0_f64, 4.0), 5.0);
    assert!(f64::zero().is_zero());
    assert!(f64::one().is_one());

    let dd = DoubleDouble::from(1.0) + DoubleDouble::from(2.0);
    assert_eq!(dd.rounded(), 3.0);

    let s = Scaled::new(2.0_f64) + Scaled::new(3.0);
    assert_eq!(s.rounded(), 5.0);
}

#[cfg(all(feature = "sum", feature = "complex", feature = "views"))]
#[test]
fn prelude_exports_sum_complex_and_views() {
    use broomstick::prelude::*;

    let values = [
        Complex64::new(1e16, 1.0),
        Complex64::new(1.0, 2.0),
        Complex64::new(-1e16, -1.0),
    ];
    let total = values.iter().sum_with::<broomstick::sum::Neumaier>();

    assert_eq!(total, Complex::new(1.0, 2.0));

    let view: VectorView<'_, Complex64> = values.as_slice().into();

    assert_eq!(view.len(), 3);
}

#[cfg(feature = "stats")]
#[test]
fn stats_distributions_and_qmc_are_exposed_under_stats_feature() {
    use broomstick::stats::{ContinuousDistribution, Normal, qmc::SobolFixed};

    let n = Normal::standard();

    assert!((n.cdf(0.0) - 0.5).abs() < 1e-15);
    assert_eq!(SobolFixed::<2>::new().unwrap().next_point(), [0.0, 0.0]);
}

#[cfg(all(feature = "interval", feature = "serde"))]
#[test]
fn root_serde_feature_enables_interval_serialization() {
    use broomstick::prelude::Interval;

    let x = Interval::from_bounds(1.0_f64, 2.5).unwrap();
    let json = serde_json::to_string(&x).unwrap();
    let decoded: Interval<f64> = serde_json::from_str(&json).unwrap();

    assert_eq!(decoded, x);
}

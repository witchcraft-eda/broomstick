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
    use broomstick::interval::TaylorModel;
    use broomstick::prelude::Interval;

    let x = Interval::from_bounds(1.0_f64, 2.5).unwrap();
    let json = serde_json::to_string(&x).unwrap();
    let decoded: Interval<f64> = serde_json::from_str(&json).unwrap();

    assert_eq!(decoded, x);

    let tm = TaylorModel::<f64, 4>::variable(x).unwrap();
    let tm_json = serde_json::to_string(&tm).unwrap();
    let tm_back: TaylorModel<f64, 4> = serde_json::from_str(&tm_json).unwrap();

    assert_eq!(tm_back, tm);
    assert!(
        serde_json::from_str::<TaylorModel<f64, 4>>(
            r#"{"coeffs":[1.0,2.0],"remainder":{"lower":0.0,"upper":0.0}}"#
        )
        .is_err()
    );
}

#[cfg(all(
    feature = "interpolation",
    feature = "complex",
    feature = "stats",
    feature = "interval",
    feature = "alloc",
    feature = "serde"
))]
#[test]
fn phase3_and_phase4_types_round_trip_and_validate_serde() {
    use broomstick::Complex64;
    use broomstick::interpolation::{
        AaaApproximant, AaaOptions, Axis, Boundary, ComplexAaaApproximant, MatrixPoleResidueModel,
        MonotoneBicubicGrid, MonotoneQuadricubicGrid, MonotoneTricubicGrid, PassivityMode,
        PoleResidueModel, SparseChebyshevGrid, StabilityPolicy, VectorAaaApproximant,
    };
    use broomstick::interval::{Interval, MultiTaylorModel};
    use broomstick::stats::discrete::{Binomial, Geometric, NegativeBinomial, Poisson};
    use broomstick::stats::extreme::{Gev, Gpd};
    use broomstick::stats::multivariate::{
        GaussianCopula, MultivariateNormal, MultivariateStudentT, StudentTCopula,
    };
    use broomstick::stats::pce::{PceBasis, PceModel, TruncationScheme};
    use broomstick::stats::{Beta, Cauchy, Gamma, Laplace};

    // Interpolation Phase-3/4 types:
    let xs: Vec<f64> = (0..30).map(|i| -1.0 + 2.0 * (i as f64) / 29.0).collect();
    let ys: Vec<f64> = xs.iter().map(|&x| 1.0 / (1.0 + x * x)).collect();
    let aaa = AaaApproximant::fit(&xs, &ys, AaaOptions::default()).unwrap();
    let aaa_back: AaaApproximant =
        serde_json::from_str(&serde_json::to_string(&aaa).unwrap()).unwrap();
    assert!((aaa_back.eval(0.37).unwrap() - aaa.eval(0.37).unwrap()).abs() <= 1e-14);
    assert!(
        serde_json::from_str::<AaaApproximant>(
            r#"{"nodes":[1.0],"num_weights":[1.0,2.0],"den_weights":[1.0],"max_error":0.0}"#
        )
        .is_err()
    );

    let zs: Vec<Complex64> = (0..30)
        .map(|i| Complex64::new(0.0, -3.0 + 6.0 * (i as f64) / 29.0))
        .collect();
    let fs: Vec<Complex64> = zs
        .iter()
        .map(|&s| Complex64::from(1.0) / (s + Complex64::from(1.5)))
        .collect();
    let caaa = ComplexAaaApproximant::fit(&zs, &fs, AaaOptions::default()).unwrap();
    let caaa_back: ComplexAaaApproximant =
        serde_json::from_str(&serde_json::to_string(&caaa).unwrap()).unwrap();
    let q_c = Complex64::new(0.0, 1.25);
    assert!(
        (caaa_back.eval(q_c).unwrap() - caaa.eval(q_c).unwrap())
            .re
            .abs()
            <= 1e-14
    );
    assert!(
        (caaa_back.eval(q_c).unwrap() - caaa.eval(q_c).unwrap())
            .im
            .abs()
            <= 1e-14
    );

    let prm = caaa
        .to_stable_pole_residue_model(&zs, &fs, StabilityPolicy::MirrorToLhp)
        .unwrap();
    let prm_back: PoleResidueModel =
        serde_json::from_str(&serde_json::to_string(&prm).unwrap()).unwrap();
    assert!(
        (prm_back.eval_complex(q_c) - prm.eval_complex(q_c))
            .re
            .abs()
            <= 1e-14
    );

    let mut hs = Vec::with_capacity(zs.len() * 4);

    for &s in &zs {
        let a = Complex64::from(0.5) / (s + Complex64::from(1.0));
        let b = Complex64::from(0.2) / (s + Complex64::from(2.0));
        hs.extend_from_slice(&[a, b, b, a]);
    }

    let vaaa = VectorAaaApproximant::fit(2, 2, &zs, &hs, AaaOptions::default()).unwrap();
    let vaaa_back: VectorAaaApproximant =
        serde_json::from_str(&serde_json::to_string(&vaaa).unwrap()).unwrap();
    for (a, b) in vaaa_back
        .eval(q_c)
        .unwrap()
        .iter()
        .zip(vaaa.eval(q_c).unwrap().iter())
    {
        assert!((a.re - b.re).abs() <= 1e-14 && (a.im - b.im).abs() <= 1e-14);
    }

    let mprm = vaaa
        .to_matrix_pole_residue_model(&zs, &hs, StabilityPolicy::MirrorToLhp)
        .unwrap();
    let mprm_back: MatrixPoleResidueModel =
        serde_json::from_str(&serde_json::to_string(&mprm).unwrap()).unwrap();
    for (a, b) in mprm_back
        .eval(q_c)
        .unwrap()
        .iter()
        .zip(mprm.eval(q_c).unwrap().iter())
    {
        assert!((a.re - b.re).abs() <= 1e-14 && (a.im - b.im).abs() <= 1e-14);
    }
    assert!(
        mprm_back
            .check_passivity(&[0.5, 2.0], PassivityMode::Scattering)
            .unwrap()
            .is_passive
    );

    let g2 = MonotoneBicubicGrid::new(
        [
            Axis::new(vec![0.0, 1.0], Boundary::Clamp),
            Axis::new(vec![0.0, 1.0], Boundary::Clamp),
        ],
        vec![0.0, 1.0, 2.0, 4.0],
        true,
    )
    .unwrap();
    let _: MonotoneBicubicGrid =
        serde_json::from_str(&serde_json::to_string(&g2).unwrap()).unwrap();

    let g3 = MonotoneTricubicGrid::new(
        [
            Axis::new(vec![0.0, 1.0], Boundary::Clamp),
            Axis::new(vec![0.0, 1.0], Boundary::Clamp),
            Axis::new(vec![0.0, 1.0], Boundary::Clamp),
        ],
        vec![0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0],
        true,
    )
    .unwrap();
    let _: MonotoneTricubicGrid =
        serde_json::from_str(&serde_json::to_string(&g3).unwrap()).unwrap();

    let g4 = MonotoneQuadricubicGrid::new(
        [
            Axis::new(vec![0.0, 1.0], Boundary::Clamp),
            Axis::new(vec![0.0, 1.0], Boundary::Clamp),
            Axis::new(vec![0.0, 1.0], Boundary::Clamp),
            Axis::new(vec![0.0, 1.0], Boundary::Clamp),
        ],
        (0..16).map(|i| i as f64).collect(),
        true,
    )
    .unwrap();
    let _: MonotoneQuadricubicGrid =
        serde_json::from_str(&serde_json::to_string(&g4).unwrap()).unwrap();

    let sg = SparseChebyshevGrid::from_fn(&[(0.0, 1.0), (0.0, 1.0)], 3, |p| p[0] * p[1]).unwrap();
    let _: SparseChebyshevGrid =
        serde_json::from_str(&serde_json::to_string(&sg).unwrap()).unwrap();

    // Stats Phase-3/4 types:
    let gpd = Gpd::new(1.0, 0.5, 0.2).unwrap();
    assert_eq!(
        serde_json::from_str::<Gpd>(&serde_json::to_string(&gpd).unwrap()).unwrap(),
        gpd
    );
    assert!(serde_json::from_str::<Gpd>(r#"{"location":0.0,"scale":-1.0,"shape":0.0}"#).is_err());

    let gev = Gev::new(0.0, 1.2, -0.1).unwrap();
    assert_eq!(
        serde_json::from_str::<Gev>(&serde_json::to_string(&gev).unwrap()).unwrap(),
        gev
    );

    let mvn = MultivariateNormal::from_covariance(vec![0.0, 1.0], &[1.0, 0.3, 0.3, 1.0]).unwrap();
    let mvn_back: MultivariateNormal =
        serde_json::from_str(&serde_json::to_string(&mvn).unwrap()).unwrap();
    assert!(
        (mvn_back.ln_pdf(&[0.2, 0.8]).unwrap() - mvn.ln_pdf(&[0.2, 0.8]).unwrap()).abs() <= 1e-14
    );

    let mvt = MultivariateStudentT::new(vec![0.0, 1.0], &[1.0, 0.2, 0.2, 1.0], 5.0).unwrap();
    let mvt_back: MultivariateStudentT =
        serde_json::from_str(&serde_json::to_string(&mvt).unwrap()).unwrap();
    assert!(
        (mvt_back.ln_pdf(&[0.2, 0.8]).unwrap() - mvt.ln_pdf(&[0.2, 0.8]).unwrap()).abs() <= 1e-14
    );

    let gcop = GaussianCopula::from_correlation(&[1.0, 0.4, 0.4, 1.0], 2).unwrap();
    let gcop_back: GaussianCopula =
        serde_json::from_str(&serde_json::to_string(&gcop).unwrap()).unwrap();
    assert_eq!(gcop_back.dim(), 2);

    let tcop = StudentTCopula::from_correlation(&[1.0, 0.4, 0.4, 1.0], 2, 4.0).unwrap();
    let tcop_back: StudentTCopula =
        serde_json::from_str(&serde_json::to_string(&tcop).unwrap()).unwrap();
    assert_eq!(tcop_back.dim(), 2);
    assert_eq!(tcop_back.df(), 4.0);

    let pce = PceModel::fit_projection(
        &[PceBasis::Hermite, PceBasis::Legendre],
        TruncationScheme::TotalDegree(2),
        3,
        |x| 1.0 + 2.0 * x[0] + 0.5 * x[1] * x[1],
    )
    .unwrap();
    let pce_back: PceModel = serde_json::from_str(&serde_json::to_string(&pce).unwrap()).unwrap();
    assert!(
        (pce_back.eval(&[0.4, -0.3]).unwrap() - pce.eval(&[0.4, -0.3]).unwrap()).abs() <= 1e-14
    );

    let beta = Beta::new(2.0, 5.0).unwrap();
    let gamma = Gamma::new(3.0, 1.5).unwrap();
    let cauchy = Cauchy::new(0.0, 1.0).unwrap();
    let laplace = Laplace::new(0.0, 2.0).unwrap();
    let bin = Binomial::new(10, 0.4).unwrap();
    let pois = Poisson::new(3.5).unwrap();
    let geom = Geometric::new(0.25).unwrap();
    let nb = NegativeBinomial::new(4.0, 0.5).unwrap();

    assert_eq!(
        serde_json::from_str::<Beta>(&serde_json::to_string(&beta).unwrap()).unwrap(),
        beta
    );
    assert_eq!(
        serde_json::from_str::<Gamma>(&serde_json::to_string(&gamma).unwrap()).unwrap(),
        gamma
    );
    assert_eq!(
        serde_json::from_str::<Cauchy>(&serde_json::to_string(&cauchy).unwrap()).unwrap(),
        cauchy
    );
    assert_eq!(
        serde_json::from_str::<Laplace>(&serde_json::to_string(&laplace).unwrap()).unwrap(),
        laplace
    );
    assert_eq!(
        serde_json::from_str::<Binomial>(&serde_json::to_string(&bin).unwrap()).unwrap(),
        bin
    );
    assert_eq!(
        serde_json::from_str::<Poisson>(&serde_json::to_string(&pois).unwrap()).unwrap(),
        pois
    );
    assert_eq!(
        serde_json::from_str::<Geometric>(&serde_json::to_string(&geom).unwrap()).unwrap(),
        geom
    );
    assert_eq!(
        serde_json::from_str::<NegativeBinomial>(&serde_json::to_string(&nb).unwrap()).unwrap(),
        nb
    );
    assert!(serde_json::from_str::<Beta>(r#"{"alpha":-1.0,"beta":2.0}"#).is_err());
    assert!(serde_json::from_str::<Binomial>(r#"{"n":10,"p":1.5}"#).is_err());

    // Interval MultiTaylorModel:
    let [x0, x1] = MultiTaylorModel::<f64, 2, 3>::variables([
        Interval::from_bounds(0.5, 1.5).unwrap(),
        Interval::from_bounds(-1.0, 2.0).unwrap(),
    ])
    .unwrap();
    let mtm = &(&x0 * &x0) + &(&x0 * &x1);
    let mtm_json = serde_json::to_string(&mtm).unwrap();
    let mtm_back: MultiTaylorModel<f64, 2, 3> = serde_json::from_str(&mtm_json).unwrap();
    assert_eq!(mtm_back, mtm);
    assert!(
        serde_json::from_str::<MultiTaylorModel<f64, 2, 3>>(
            r#"{"coeffs":[1.0,2.0],"remainder":{"lower":0.0,"upper":0.0}}"#
        )
        .is_err()
    );

    // Phase-5 GP & GEK validated serde round-trip + corruption rejection:
    let gp_pts: [&[f64]; 4] = [&[-0.6, -0.4], &[0.7, -0.5], &[-0.3, 0.8], &[0.5, 0.6]];
    let gp_vals = [0.4, 0.9, -0.2, 0.7];
    let gp_grads: [&[f64]; 4] = [&[0.3, -0.2], &[-0.4, 0.5], &[0.2, 0.1], &[-0.1, -0.3]];
    let ard_m52 = broomstick::interpolation::GpKernel::ArdMatern52 {
        length_scales: vec![1.1, 1.4],
        variance: 1.2,
    };
    let gp =
        broomstick::interpolation::GaussianProcess::fit(&gp_pts, &gp_vals, ard_m52.clone(), 1e-6)
            .unwrap();
    let gp_json = serde_json::to_string(&gp).unwrap();
    let gp_back: broomstick::interpolation::GaussianProcess =
        serde_json::from_str(&gp_json).unwrap();
    assert!(
        (gp_back.predict_mean(&[0.1, 0.2]).unwrap() - gp.predict_mean(&[0.1, 0.2]).unwrap()).abs()
            <= 1e-14
    );
    let mut corrupt_gp: serde_json::Value = serde_json::from_str(&gp_json).unwrap();
    corrupt_gp["chol_l"] = serde_json::json!(vec![0.0_f64; 16]);
    assert!(
        serde_json::from_value::<broomstick::interpolation::GaussianProcess>(corrupt_gp).is_err()
    );

    let gek = broomstick::interpolation::GradientEnhancedGp::fit(
        &gp_pts, &gp_vals, &gp_grads, ard_m52, 1e-6, 1e-6,
    )
    .unwrap();
    let gek_json = serde_json::to_string(&gek).unwrap();
    let gek_back: broomstick::interpolation::GradientEnhancedGp =
        serde_json::from_str(&gek_json).unwrap();
    assert!(
        (gek_back.predict_mean(&[0.1, 0.2]).unwrap() - gek.predict_mean(&[0.1, 0.2]).unwrap())
            .abs()
            <= 1e-14
    );
    let mut corrupt_gek: serde_json::Value = serde_json::from_str(&gek_json).unwrap();
    corrupt_gek["alpha"] = serde_json::json!([1.0]);
    assert!(
        serde_json::from_value::<broomstick::interpolation::GradientEnhancedGp>(corrupt_gek)
            .is_err()
    );

    // Phase-5 ticks & viz serde round-trip + SiPrefix validation:
    let si = broomstick::core::ticks::si_engineering_ticks(
        0.0,
        500e-9,
        broomstick::core::ticks::TickConfig::default(),
    )
    .unwrap();
    let si_back: broomstick::core::ticks::SiTickLayout =
        serde_json::from_str(&serde_json::to_string(&si).unwrap()).unwrap();
    assert_eq!(si_back.prefix, si.prefix);
    assert_eq!(
        si_back.scaled_major,
        vec![0.0, 100.0, 200.0, 300.0, 400.0, 500.0]
    );
    assert_eq!(si_back.scaled_minor.len(), si.scaled_minor.len());
    assert!(
        serde_json::from_str::<broomstick::core::ticks::SiPrefix>(
            r#"{"exponent":5,"symbol":"bogus","scale":1e5}"#
        )
        .is_err()
    );

    let kde = broomstick::stats::viz::kde_1d(
        &[-1.0, -0.4, 0.0, 0.5, 1.2],
        16,
        broomstick::stats::viz::KdeBandwidth::Silverman,
    )
    .unwrap();
    let kde_back: broomstick::stats::viz::KdeResult =
        serde_json::from_str(&serde_json::to_string(&kde).unwrap()).unwrap();
    assert_eq!(kde_back.grid.len(), kde.grid.len());
}

#[cfg(all(
    feature = "interpolation",
    feature = "differentiation",
    feature = "stats"
))]
#[test]
fn gp_lml_gradient_matches_reverse_tape_and_chains_with_log_ei() {
    use broomstick::differentiation::ReverseTape;
    use broomstick::interpolation::gp::{GaussianProcess, GpKernel};
    use broomstick::stats::acquisition::{ObjectiveSense, log_expected_improvement};

    // 2-point 2D GP: verify analytical LML gradient against exact ReverseTape AD.
    let p0 = [0.0_f64, 0.0];
    let p1 = [0.8_f64, -0.5];
    let pts: [&[f64]; 2] = [&p0, &p1];
    let ys = [0.25_f64, 1.35];
    let (var, l0, l1, noise) = (1.4_f64, 0.9_f64, 1.3_f64, 0.05_f64);

    let gp = GaussianProcess::fit(
        &pts,
        &ys,
        GpKernel::ArdSquaredExponential {
            length_scales: vec![l0, l1],
            variance: var,
        },
        noise,
    )
    .unwrap();
    let ana = gp.log_marginal_likelihood_gradient();

    // Record exact 2x2 GP log marginal likelihood in log-hyperparameters via ReverseTape.
    let tape = ReverseTape::<f64>::new();
    let log_var = tape.var(var.ln());
    let log_l0 = tape.var(l0.ln());
    let log_l1 = tape.var(l1.ln());
    let log_n = tape.var(noise.ln());

    let v = log_var.exp();
    let ell0 = log_l0.exp();
    let ell1 = log_l1.exp();
    let nv = log_n.exp();

    let mean_y = f64::midpoint(ys[0], ys[1]);
    let y0 = ys[0] - mean_y;
    let y1 = ys[1] - mean_y;

    let d0 = tape.constant(p0[0] - p1[0]) / ell0;
    let d1 = tape.constant(p0[1] - p1[1]) / ell1;
    let r2 = d0 * d0 + d1 * d1;
    let k01 = v * (tape.constant(-0.5) * r2).exp();
    let a = v + nv;
    let det = a * a - k01 * k01;
    let quad = (a * tape.constant(y0 * y0 + y1 * y1) - tape.constant(2.0 * y0 * y1) * k01) / det;
    let lml =
        tape.constant(-0.5) * (quad + det.ln() + tape.constant(2.0 * core::f64::consts::TAU.ln()));

    let mut adjoints = vec![0.0_f64; tape.len()];
    tape.backward_into(lml, &mut adjoints).unwrap();

    assert!((ana.d_log_variance - adjoints[log_var.id()]).abs() < 1e-12);
    assert!((ana.d_log_length_scales[0] - adjoints[log_l0.id()]).abs() < 1e-12);
    assert!((ana.d_log_length_scales[1] - adjoints[log_l1.id()]).abs() < 1e-12);
    assert!((ana.d_log_noise_variance - adjoints[log_n.id()]).abs() < 1e-12);

    // Chain GP predictive gradients with LogEI gradients cleanly.
    let pg = gp.predict_with_gradient(&[0.3, -0.1]).unwrap();
    let lei =
        log_expected_improvement(pg.mean, pg.std_dev, 1.35, 0.0, ObjectiveSense::Maximize).unwrap();
    let mut grad_x = [0.0_f64; 2];
    lei.chain_grad(&pg.mean_grad, &pg.std_dev_grad(), &mut grad_x)
        .unwrap();
    assert!(grad_x.iter().all(|g| g.is_finite()));
}

#[cfg(all(
    feature = "interpolation",
    feature = "stats",
    feature = "differentiation",
    feature = "alloc",
    feature = "serde"
))]
#[test]
fn phase6_bs23_facade_integration_and_serde_validation() {
    use broomstick::interpolation::{FidelityObservations, GpKernel, MultiFidelityGek};
    use broomstick::stats::{
        CusumConfig, MassMatrixAdaptation, NutsConfig, PeltCost, PeltOptions, SinkhornOptions,
        cusum_detect, nuts_sample_tape, owen_sobol_integrate, pelt_changepoints,
        sinkhorn_divergence, wasserstein_1d,
    };

    // 1. MultiFidelityGek serde round-trip + malformed rejection.
    let lp: [&[f64]; 3] = [&[0.0], &[0.5], &[1.0]];
    let ly = [0.0, 0.5, 1.0];
    let lg: [&[f64]; 3] = [&[1.0], &[1.0], &[1.0]];
    let hp: [&[f64]; 2] = [&[0.25], &[0.75]];
    let hy = [0.6, 1.6];
    let hg: [&[f64]; 2] = [&[2.0], &[2.0]];

    let mf = MultiFidelityGek::fit(
        FidelityObservations::with_gradients(&lp, &ly, &lg, 1e-6, 1e-6),
        FidelityObservations::with_gradients(&hp, &hy, &hg, 1e-6, 1e-6),
        GpKernel::Matern52 {
            length_scale: 1.0,
            variance: 1.0,
        },
        GpKernel::SquaredExponential {
            length_scale: 1.5,
            variance: 0.2,
        },
        2.0,
    )
    .unwrap();

    let json = serde_json::to_string(&mf).unwrap();
    let back: MultiFidelityGek = serde_json::from_str(&json).unwrap();
    assert!((back.predict_mean(&[0.5]).unwrap() - mf.predict_mean(&[0.5]).unwrap()).abs() <= 1e-14);

    let bad_json = json.replace("\"n_low\":3", "\"n_low\":0");
    assert!(serde_json::from_str::<MultiFidelityGek>(&bad_json).is_err());

    // 2. ReverseTape-wired NUTS through root facade.
    let cfg = NutsConfig {
        num_samples: 80,
        num_warmup: 40,
        initial_step_size: 0.3,
        max_tree_depth: 6,
        target_accept: 0.8,
        adapt_step_size: true,
        mass_matrix_adaptation: MassMatrixAdaptation::Diagonal,
        initial_mass_matrix: None,
        max_energy_error: 1_000.0,
        seed: 123,
    };
    let rep = nuts_sample_tape(&[0.0], &cfg, |tape, v| {
        let half = tape.constant(-0.5);
        half * v[0] * v[0]
    })
    .unwrap();
    assert_eq!(rep.num_samples, 80);

    // 3. Owen-Sobol RQMC + Wasserstein/Sinkhorn + PELT/CUSUM facade checks.
    let est = owen_sobol_integrate(2, 64, 4, 7, |u| u[0] + u[1]).unwrap();
    assert!((est.mean - 1.0).abs() < 1e-3);

    assert!((wasserstein_1d(&[0.0, 1.0], &[1.0, 2.0], 1.0).unwrap() - 1.0).abs() < 1e-14);
    let div = sinkhorn_divergence(
        &[0.0, 0.0, 1.0, 1.0],
        None,
        &[0.0, 0.0, 1.0, 1.0],
        None,
        2,
        SinkhornOptions::default(),
    )
    .unwrap();
    assert!(div < 1e-10);

    let pelt = pelt_changepoints(
        &[0.0, 0.0, 0.0, 0.0, 5.0, 5.0, 5.0, 5.0],
        PeltOptions::new(PeltCost::L2Mean, 5.0),
    )
    .unwrap();
    assert_eq!(pelt.changepoints, vec![4]);

    let cusum = cusum_detect(
        &[0.0, 0.0, 0.0, 3.0, 3.0, 3.0],
        CusumConfig::new(0.0, 1.0).with_thresholds(0.5, 4.0),
    )
    .unwrap();
    assert!(!cusum.alarms.is_empty());
}

#[cfg(all(
    feature = "interval",
    feature = "interpolation",
    feature = "alloc",
    feature = "serde"
))]
#[test]
fn phase6_bs24_facade_integration_and_serde_validation() {
    use broomstick::interpolation::{
        ChebFun1D, ChebFun2D, RobinBc, solve_bvp_1d, solve_bvp_2d, solve_nonlinear_bvp_1d,
    };
    use broomstick::interval::{
        EnclosureError, FlowCoeff, FlowJet, FlowpipeOptions, GlobalOptOptions, Interval,
        MultiTaylorModel, OdeVectorField, certified_global_extrema, integrate_flowpipe,
    };

    struct DecayOde;

    impl OdeVectorField<1> for DecayOde {
        fn eval<S: FlowCoeff, const K: usize>(
            &self,
            state: &[FlowJet<S, K>; 1],
        ) -> Result<[FlowJet<S, K>; 1], EnclosureError> {
            Ok([-&state[0]])
        }
    }

    // 1. Certified global extrema over a continuous 1D box.
    let dom = [Interval::from_bounds(-1.5, 1.5).unwrap()];
    let ext = certified_global_extrema::<1, 3, _>(
        dom,
        GlobalOptOptions::default()
            .with_tolerances(1e-6, 1e-5)
            .with_max_boxes(500),
        |v| {
            let x = &v[0];
            Ok(&(x * x) - &MultiTaylorModel::constant(1.0)?)
        },
    )
    .unwrap();
    assert!(ext.min.value_enclosure.contains(-1.0));
    assert!(ext.max.value_enclosure.contains(1.25));

    // 2. Verified Taylor-Model ODE flowpipe on x' = -x, x(0) in [0.99, 1.01].
    let flow = integrate_flowpipe::<1, 2, 4, _>(
        &DecayOde,
        [Interval::from_bounds(0.99, 1.01).unwrap()],
        FlowpipeOptions::new(1.0, 0.1).with_remainder_tol(1e-6, 100),
    )
    .unwrap();
    assert!(flow.reached_t_end);
    assert!(flow.final_enclosure[0].contains((-1.0_f64).exp()));

    // 3. ChebFun1D / ChebFun2D + 1D/2D BVP + validated serde round-trip.
    let f1 = ChebFun1D::from_fn(-1.0, 1.0, 1e-13, |x| (3.0 * x).sin()).unwrap();
    let f1_back: ChebFun1D = serde_json::from_str(&serde_json::to_string(&f1).unwrap()).unwrap();
    assert!((f1_back.eval(0.4).unwrap() - (1.2_f64).sin()).abs() < 1e-13);
    assert!(serde_json::from_str::<ChebFun1D>(r#"{"domain":[1.0,0.0],"coeffs":[1.0]}"#).is_err());

    let bvp1 = solve_bvp_1d(
        0.0,
        1.0,
        RobinBc::dirichlet(0.0),
        RobinBc::dirichlet(1.0),
        1e-13,
        |_| 1.0,
        |_| 0.0,
        |_| 0.0,
        |_| 2.0,
    )
    .unwrap();
    // u'' = 2, u(0) = 0, u(1) = 1 -> exact u(x) = x^2.
    assert!((bvp1.eval(0.5).unwrap() - 0.25).abs() < 1e-13);

    let bvp_nl = solve_nonlinear_bvp_1d(
        0.0,
        1.0,
        RobinBc::dirichlet(0.0),
        RobinBc::dirichlet(1.0),
        1e-13,
        15,
        |x| x,
        |x, u, _| (2.0 + u * u - x * x * x * x, 2.0 * u, 0.0),
    )
    .unwrap();
    assert!((bvp_nl.eval(0.5).unwrap() - 0.25).abs() < 1e-13);

    let bvp2 = solve_bvp_2d(
        (0.0, 1.0),
        (0.0, 1.0),
        0.0,
        1e-13,
        |_, _| 4.0,
        |x, y| x * x + y * y,
    )
    .unwrap();
    let bvp2_back: ChebFun2D =
        serde_json::from_str(&serde_json::to_string(&bvp2).unwrap()).unwrap();
    assert!((bvp2_back.eval(0.4, 0.6).unwrap() - (0.16 + 0.36)).abs() < 1e-13);
    assert!(
        serde_json::from_str::<ChebFun2D>(
            r#"{"x_domain":[0.0,1.0],"y_domain":[0.0,1.0],"nx":2,"ny":2,"coeffs":[1.0]}"#
        )
        .is_err()
    );
}

#[cfg(all(
    feature = "core",
    feature = "compress",
    feature = "exact",
    feature = "simd",
    feature = "stats",
    feature = "roots",
    feature = "interpolation",
    feature = "differentiation",
    feature = "alloc"
))]
#[test]
fn broomstick_0_6_facade_exports_bs35_to_bs38() {
    use broomstick::compress::{CompressWorkspace, ZfpBlockCodec};
    use broomstick::core::special::{
        debye_1, debye_3, dilog, fermi_dirac_1_2, inv_fermi_dirac_1_2,
    };
    use broomstick::differentiation::{
        CompiledWorkspace, Dual, GraphBuilder, ReverseTape, implicit_jvp_into,
    };
    use broomstick::exact::{I256, QuadDouble, orient2d_exact};
    use broomstick::interpolation::{
        Axis, Boundary, DenseOutputPoly, MonotoneBicubicGrid, TrigCurve,
    };
    use broomstick::prelude::BranchlessReal;
    use broomstick::roots::{StepController, StepControllerConfig, StepControllerKind};
    use broomstick::simd::lanes::F64x4;
    use broomstick::simd::scan::{BlockMinMax, argmin, block_min_max_into};
    use broomstick::stats::rng::{Philox4x64, sample_normal};
    use broomstick::stats::streaming::OnlineHigherMoments;

    // BS35: Single generic BranchlessReal function across f64, F64x4, Dual<F64x4>, RevVar, QuadDouble.
    fn diode_like<T: BranchlessReal>(v: T) -> T {
        let e = v.limexp(20.0);
        let pos = v.gt(v.zero_like());
        T::select(pos, e - v.one_like(), v.constant_like(-0.5) * v.softplus())
    }

    let v_f64 = diode_like(1.5_f64);
    let v_simd = diode_like(F64x4::splat(1.5));
    let v_dual_simd = diode_like(Dual::new(F64x4::splat(1.5), F64x4::splat(1.0)));
    let v_qd = diode_like(QuadDouble::from(1.5));

    let tape = ReverseTape::<f64>::new();
    let rv = diode_like(tape.var(1.5));
    let mut adj = vec![0.0_f64; tape.len()];
    tape.backward_into(rv, &mut adj).unwrap();

    assert!((v_simd.to_array()[0] - v_f64).abs() < 1.0e-15);
    assert!((v_dual_simd.value.to_array()[0] - v_f64).abs() < 1.0e-15);
    assert!((v_dual_simd.tangent.to_array()[0] - adj[0]).abs() < 1.0e-14);
    assert!((v_qd.to_f64() - v_f64).abs() < 1.0e-15);

    // BS35 scan + pyramid.
    let xs = [3.0_f64, -1.0, 4.0, -5.0, 2.0, 6.0, -2.0, 1.0];
    assert_eq!(argmin(&xs), Some((3, -5.0)));

    let mut lod = [BlockMinMax {
        first: 0.0,
        min: 0.0,
        max: 0.0,
        last: 0.0,
    }; 2];
    assert_eq!(block_min_max_into(&xs, 4, &mut lod).unwrap(), 2);
    assert_eq!(lod[0].min, -5.0);
    assert_eq!(lod[1].max, 6.0);

    // BS36 compress + exact.
    let mut ws = CompressWorkspace::new();
    let mut cbuf = vec![0_u8; ZfpBlockCodec::max_compressed_len_f64(xs.len())];
    let mut out = vec![0.0_f64; xs.len()];
    let codec = ZfpBlockCodec::with_abs_error(1.0e-6).unwrap();
    let nbytes = codec.compress_f64_into(&xs, &mut cbuf, &mut ws).unwrap();
    assert_eq!(
        ZfpBlockCodec::decompress_f64_into(&cbuf[..nbytes], &mut out, &mut ws).unwrap(),
        xs.len()
    );

    assert!(orient2d_exact([0.0, 0.0], [1.0, 0.0], [0.0, 1.0]) > 0.0);
    assert_eq!(I256::from_i64(42) + I256::from_i64(-42), I256::ZERO);

    // BS37 RNG, streaming, step controller, periodic/dense/cached-cell interpolation.
    let mut rng = Philox4x64::new([1, 2], [0, 0, 0, 0]);
    let mut mom = OnlineHigherMoments::new();

    for _ in 0..32 {
        mom.push(sample_normal(&mut rng));
    }

    assert_eq!(mom.count(), 32);

    let mut ctrl =
        StepController::new(StepControllerConfig::new(StepControllerKind::H211b, 3)).unwrap();
    let dec = ctrl.propose(0.01, 0.5, true).unwrap();
    assert!(dec.next_h > 0.0);

    let trig = TrigCurve::new(1.0, &[0.0, 1.0, 0.0, -1.0]).unwrap();
    assert!((trig.eval(0.25) - 1.0).abs() < 1.0e-13);

    let poly = DenseOutputPoly::<4>::from_monomial(0.0, 1.0, &[1.0, 2.0, 3.0]).unwrap();
    assert!((poly.eval(0.5) - 2.75).abs() < 1.0e-14);

    let g2 = MonotoneBicubicGrid::new(
        [
            Axis::new(vec![0.0, 1.0], Boundary::Clamp),
            Axis::new(vec![0.0, 1.0], Boundary::Clamp),
        ],
        vec![0.0, 1.0, 2.0, 4.0],
        true,
    )
    .unwrap();
    let mut hint = [0_usize; 2];
    let (v_hint, _) = g2.eval_with_grad_hint([0.4, 0.6], &mut hint).unwrap();
    let (v_direct, _) = g2.eval_with_grad([0.4, 0.6]).unwrap();
    assert_eq!(v_hint.to_bits(), v_direct.to_bits());

    // BS38 implicit AD, CompiledTape, Fermi-Dirac / dilog / Debye.
    let mut x_dot = [0.0_f64; 1];
    let mut rhs = [0.0_f64; 1];
    implicit_jvp_into(
        &[1.0_f64],
        |dp, out_r| {
            out_r[0] = -dp[0];
        },
        |r, out_x| {
            out_x[0] = r[0] * 0.5;
            Ok(())
        },
        &mut rhs,
        &mut x_dot,
    )
    .unwrap();
    assert!((x_dot[0] - 0.5).abs() < 1.0e-14);

    let gb = GraphBuilder::<f64>::new();
    let gx = gb.input();
    let gy = gx * gx + gx.exp();
    let compiled = gb.compile(&[gy]).unwrap();
    let mut cws = CompiledWorkspace::for_tape(&compiled);
    let mut c_out = [0.0_f64; 1];
    let mut c_grad = [0.0_f64; 1];
    compiled
        .eval_and_grad_into(&[1.0], &[1.0], &mut c_out, &mut c_grad, &mut cws)
        .unwrap();
    assert!((c_grad[0] - (2.0 + core::f64::consts::E)).abs() < 1.0e-14);

    let f12 = fermi_dirac_1_2(2.0_f64);
    assert!((inv_fermi_dirac_1_2(f12) - 2.0).abs() < 1.0e-13);
    assert!((dilog(1.0_f64) - core::f64::consts::PI * core::f64::consts::PI / 6.0).abs() < 1.0e-14);
    assert!((debye_1(0.0_f64) - 1.0).abs() < 1.0e-15);
    assert!((debye_3(0.0_f64) - 1.0).abs() < 1.0e-15);
}

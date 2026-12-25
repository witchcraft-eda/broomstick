use broomstick_core::{Float, Scaled};
use broomstick_sum::{
    Accumulator, BlockedNeumaier, Kahan, Naive, Neumaier, ProductAccumulator, SumAlgorithm, SumExt,
    WideNeumaier, scaled_mean, sum_products,
};

#[test]
fn products_handle_empty_arrays_long_chains_and_non_finite_factors() {
    assert_eq!(sum_products::<f64, 0>([[], []]), 2.0);
    assert_eq!(sum_products::<f32, 2>([]), 0.0);
    assert_eq!(sum_products([[2.0_f64], [-1.0]]), 1.0);
    assert_eq!(sum_products([[f64::INFINITY, 2.0]]), f64::INFINITY);
    assert_eq!(
        sum_products([[1.0, f64::INFINITY, -2.0]]),
        f64::NEG_INFINITY
    );
    assert!(sum_products([[f64::INFINITY, 1.0, 0.0]]).is_nan());
    assert!(sum_products([[1.0, f64::NAN, 1.0]]).is_nan());

    let mut factors = [1.5_f64; 4096];
    factors[2048..].fill(0.75);

    let expected = 1.125_f64.powf(2048.0);

    assert!(
        sum_products([factors])
            .to_bits()
            .abs_diff(expected.to_bits())
            <= 1
    );
}

#[test]
fn reducing_an_iterator_matches_streaming() {
    fn check<A: SumAlgorithm>() {
        let mut state = A::start::<f32>();
        let values = [1e20_f32, 2.0, -1e20, 3.0, 0.25];

        for value in values {
            A::add(&mut state, value);
        }

        assert_eq!(A::total::<f32>(state), A::sum(values));
        assert_eq!(A::sum::<f64>([]).to_bits(), 0);
        assert_eq!(A::sum([1.0, f64::INFINITY, 3.0]), f64::INFINITY);
        assert!(A::sum([f32::INFINITY, f32::NEG_INFINITY]).is_nan());
    }

    check::<Naive>();
    check::<Kahan>();
    check::<Neumaier>();
    check::<WideNeumaier>();
    check::<BlockedNeumaier>();

    assert_eq!(
        BlockedNeumaier::sum([f64::MAX, f64::MAX, -f64::MAX, -f64::MAX]),
        0.0
    );
    assert_eq!(WideNeumaier::sum([f32::MAX, f32::MAX, -f32::MAX]), f32::MAX);
}

#[test]
fn mean_retains_range_and_handles_empty_input() {
    assert_eq!(scaled_mean([f64::MAX, f64::MAX].into_iter()), f64::MAX);
    assert!(scaled_mean(std::iter::empty()).is_nan());
}

#[test]
fn arrays_and_borrowed_values_share_the_streaming_policy() {
    let values = [[1e16, -1e16], [1.0, 3.0], [-1e16, 1e16]];
    let mut total = Accumulator::<[f64; 2]>::new();

    for row in &values {
        total.add_ref(row);
    }

    assert_eq!(total.total(), [1.0, 3.0]);
    assert_eq!(values.iter().sum_with::<Neumaier>(), [1.0, 3.0]);
    assert_eq!(values.into_iter().sum_with::<Naive>(), [0.0, 4.0]);
}

#[test]
fn product_and_addend_keep_separate_exponents() {
    let mut dot = ProductAccumulator::<f64>::new();
    dot.add_product(f64::MAX, 2.0);
    dot.add_term(3.0);
    dot.sub_product(f64::MAX, 2.0);

    assert_eq!(dot.total(), 3.0);
}

#[test]
fn scaled_real_ratios_preserve_zero_division_and_signs() {
    use broomstick_sum::scaled_dot_with_norms;

    let dot = |x| scaled_dot_with_norms(&[1_f64], &[x]).unwrap().0;

    for x in [-1., 0., 1.] {
        for y in [-1., 0., 1.] {
            let expected: f64 = x / y;

            for actual in [dot(x).ratio(dot(y)), dot(x).div_real(dot(y))] {
                if expected.is_nan() {
                    assert!(actual.is_nan());
                } else {
                    assert_eq!(actual.to_bits(), expected.to_bits());
                }
            }
        }
    }
}

#[test]
fn normalized_products_preserve_extreme_ratios_and_zero() {
    fn check<F: Float>() {
        let large = Scaled::new(F::MAX);
        let mut sum = ProductAccumulator::new();
        sum.add_product(-F::MAX, F::MAX);

        let (sign, scale) = sum.normalized();

        assert_eq!(sign, -F::ONE);
        assert_eq!(scale.ratio(large), F::MAX);

        let (zero, scale) = ProductAccumulator::<F>::new().normalized();

        assert_eq!((zero, scale.rounded()), (F::ZERO, F::ONE));
    }

    check::<f32>();
    check::<f64>();
}

#[test]
fn triple_products_avoid_intermediate_overflow() {
    let mut sum = ProductAccumulator::new();
    sum.add_triple_product(2.0_f64, 1e308, 0.25);

    assert_eq!(sum.rounded(), 5e307);
}

#[test]
fn product_residuals_match_exact_integer_arithmetic() {
    fn check<F: Float>(precision: u32) {
        // Each factor has denominator 2^precision. Its product needs up
        // to 106 bits, so i128 is an independent exact reference for both types.
        let unit = 1_i128 << precision;
        let scalar = |n: i128| F::from_f64(n as f64 / unit as f64);

        for i in [1, 3, 17, 127, 1023] {
            for j in [1, 2, 13, 65, 1025] {
                let left = unit + i;
                let right = unit - j;
                let leading = unit + i - j;
                let numerator = left * right - leading * unit;
                let expected = F::from_f64(numerator as f64 / (unit * unit) as f64);

                let mut sum = ProductAccumulator::new();
                sum.add_product(scalar(left), scalar(right));
                sum.sub_term(scalar(leading));

                assert_eq!(sum.rounded(), expected);
            }
        }
    }

    check::<f32>(23);
    check::<f64>(52);
}

#[test]
fn blocks_continue_at_the_next_lane_after_scalar_updates() {
    use broomstick_sum::lanes::BlockedCompensated;

    // Starting the block in lane zero would overflow before cancellation.
    let mut state = BlockedCompensated::new();
    state.add(f64::MAX);
    state.add_block([f64::MAX, 2., 3., -f64::MAX]);
    state.add(-f64::MAX);

    assert_eq!(state.total(), 5.);
}

#[test]
fn adaptive_and_scaled_dot_respect_length_headroom_and_nan_norms() {
    use broomstick_sum::{adaptive_dot, scaled_dot_with_norms};

    // Individual entries are below MAX.sqrt(), yet partial sums exceed MAX before canceling.
    let s = 0.75 * f64::MAX.sqrt();
    let a = [s, s, s, s];
    let b = [s, s, -s, -s];
    assert_eq!(adaptive_dot(&a, &b).unwrap(), 0.0);

    let (dot, sa, sb) = scaled_dot_with_norms(&a, &b).unwrap();
    assert!(dot.is_zero());
    assert_eq!((sa, sb), (s, s));

    // NaN inputs propagate into both the dot product and the corresponding infinity norm.
    let (dot, sa, sb) = scaled_dot_with_norms(&[1.0_f64, f64::NAN], &[2.0, 3.0]).unwrap();
    assert!(dot.mantissa.is_nan());
    assert!(sa.is_nan());
    assert_eq!(sb, 3.0);
}

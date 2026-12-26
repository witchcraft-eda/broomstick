//! Integration tests for compensated summation and dot-product reductions.

use broomstick_core::{Float, Scaled};
use broomstick_sum::{
    Accumulator, BlockedNeumaier, ExactSum, Kahan, LengthMismatch, Naive, Neumaier,
    ProductAccumulator, SumAlgorithm, SumExt, WideNeumaier, dot2, scaled_mean, sum_products,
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
    check::<ExactSum>();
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

#[test]
fn accumulators_support_extend_from_iterator_and_merge() {
    use broomstick_sum::ScaledSum;

    // Every SumAlgorithm merges cleanly across cancellation and non-finite inputs.
    fn check_compensated<A: SumAlgorithm>() {
        let mut x = Accumulator::<f64, A>::from_iter([1e16, 1.0]);
        let y = Accumulator::<f64, A>::from_iter([-1e16, 2.0]);

        x.merge(y);
        assert_eq!(x.total(), 3.0);

        let mut inf = Accumulator::<f64, A>::from_iter([f64::INFINITY]);

        inf.merge(Accumulator::<f64, A>::from_iter([1.0]));
        assert_eq!(inf.total(), f64::INFINITY);

        let mut nan = Accumulator::<f64, A>::from_iter([f64::INFINITY]);

        nan.merge(Accumulator::<f64, A>::from_iter([f64::NEG_INFINITY]));
        assert!(nan.total().is_nan());
    }

    // FromIterator + Extend + merge under severe cancellation.
    let mut left: Accumulator<f64> = [1e16, 1.0].into_iter().collect();
    left.extend([0.5, 0.25]);
    let right: Accumulator<f64> = [-1e16, 0.25].into_iter().collect();

    left.merge(right);
    assert_eq!(left.total(), 2.0);

    // Works with borrowed elements, arrays, and integers.
    let rows = [[1e16_f64, -1e16], [1.0, 2.0]];
    let mut a: Accumulator<&[f64; 2]> = rows.iter().collect();
    let more = [[-1e16_f64, 1e16], [3.0, 4.0]];
    let b: Accumulator<&[f64; 2]> = more.iter().collect();

    a.merge(b);
    assert_eq!(a.total(), [4.0, 6.0]);

    let mut ints: Accumulator<i64> = [10, 20].into_iter().collect();

    ints.merge([30, 40].into_iter().collect());
    assert_eq!(ints.total(), 100);

    check_compensated::<Neumaier>();
    check_compensated::<Kahan>();
    check_compensated::<WideNeumaier>();
    check_compensated::<ExactSum>();
    check_compensated::<BlockedNeumaier>();

    let mut naive = Accumulator::<f64, Naive>::from_iter([1.0, 2.0]);

    naive.merge(Accumulator::<f64, Naive>::from_iter([3.0, 4.0]));
    assert_eq!(naive.total(), 10.0);

    // WideNeumaier preserves f32 sums exceeding f32::MAX across merges before rounding.
    let mut w1 = Accumulator::<f32, WideNeumaier>::from_iter([f32::MAX, 1.0]);
    let w2 = Accumulator::<f32, WideNeumaier>::from_iter([f32::MAX, -f32::MAX]);

    w1.merge(w2);
    assert_eq!(w1.total(), f32::MAX);

    // ScaledSum::merge preserves both corrections across extreme exponents.
    let tiny = f64::from_bits(1);
    let mut s1 = ScaledSum::new();
    s1.add_product(Scaled::new(f64::MAX), Scaled::new(f64::MAX));
    s1.add(Scaled::new(tiny));

    let mut s2 = ScaledSum::new();
    s2.add_product(Scaled::new(-f64::MAX), Scaled::new(f64::MAX));
    s2.add(Scaled::new(tiny));

    s1.merge(s2);
    assert_eq!(s1.total().rounded(), 2.0 * tiny);

    let mut s_inf = ScaledSum::<f64>::new();
    s_inf.add(Scaled::new(f64::INFINITY));

    let mut s_neg = ScaledSum::<f64>::new();
    s_neg.add(Scaled::new(f64::NEG_INFINITY));

    s_inf.merge(s_neg);
    assert!(s_inf.total().rounded().is_nan());

    // ProductAccumulator::merge preserves extended-range products across chunks.
    let mut p1 = ProductAccumulator::<f64>::new();
    p1.add_product(f64::MAX, 2.0);
    p1.add_term(1.5);

    let mut p2 = ProductAccumulator::<f64>::new();
    p2.sub_product(f64::MAX, 2.0);
    p2.add_term(2.5);

    p1.merge(p2);
    assert_eq!(p1.total(), 4.0);
}

#[test]
fn accumulator_add_product_supports_f32_f64_and_all_algorithms() {
    fn check<F: Float + broomstick_sum::ProductAccumulable<Total = F>, A: SumAlgorithm>() {
        let e = F::EPSILON;
        let mut acc = Accumulator::<F, A>::default();

        acc.add_product(F::ONE + e, F::ONE - e);
        acc.add(-F::ONE);

        assert_eq!(acc.total(), -e * e);
    }

    check::<f32, Neumaier>();
    check::<f64, Neumaier>();
    check::<f32, WideNeumaier>();
    check::<f64, WideNeumaier>();
    check::<f32, ExactSum>();
    check::<f64, ExactSum>();
    check::<f32, BlockedNeumaier>();
    check::<f64, BlockedNeumaier>();

    // Kahan retains the FMA residual when not masked by equal-magnitude cancellation.
    let e32 = f32::EPSILON;
    let mut k32 = Accumulator::with_algorithm(Kahan);

    k32.add(-1.0_f32);
    k32.add_product(1.0 + e32, 1.0 - e32);

    assert_eq!(k32.total(), -e32 * e32);

    let e64 = f64::EPSILON;
    let mut k64 = Accumulator::with_algorithm(Kahan);

    k64.add(-1.0_f64);
    k64.add_product(1.0 + e64, 1.0 - e64);

    assert_eq!(k64.total(), -e64 * e64);

    // Naive still accumulates product + residual without NaN on overflow.
    let mut naive = Accumulator::with_algorithm(Naive);

    naive.add_product(f64::MAX, 2.0);

    assert_eq!(naive.total(), f64::INFINITY);
}

#[test]
fn exact_sum_and_dot2_recover_accuracy_under_catastrophic_cancellation() {
    // Condition number κ ≈ 2e16 where single-word summation loses precision.
    let mut terms = Vec::with_capacity(2005);

    terms.push(1.0e16_f64);

    for _ in 0..1000 {
        terms.push(1.0 / 3.0);
        terms.push(-1.0 / 3.0);
    }

    terms.push(1.0e-1);
    terms.push(-1.0e16_f64);
    terms.push(0.25);

    let exact = ExactSum::sum(terms.iter().copied());

    assert!((exact - 0.35).abs() <= 4.0 * f64::EPSILON);

    // ExactSum::merge preserves both low words across full high-word cancellation.
    let mut left = Accumulator::<f64, ExactSum>::from_iter([1.0e16, 1.0]);
    let right = Accumulator::<f64, ExactSum>::from_iter([-1.0e16, 1.0e-15]);

    left.merge(right);
    assert_eq!(left.total(), 1.0 + 1.0e-15);

    // Ogita-Rump-Oishi Dot2 recovers exact inner products at κ ≈ 2^54 where
    // ordinary floating-point dot products cancel completely to zero.
    let delta = 2.0_f64.powi(-27);
    let a = [1.0 + delta, -1.0];
    let b = [1.0 - delta, 1.0];
    let exact_dot = -(delta * delta);
    let naive_dot: f64 = a.iter().zip(&b).map(|(&u, &v)| u * v).sum();
    let d2 = dot2(&a, &b).unwrap();

    assert_eq!(naive_dot, 0.0);
    assert_eq!(d2, exact_dot);

    // Larger ill-conditioned dot product (κ ≈ 10^16 across 202 entries).
    let mut x = Vec::with_capacity(202);
    let mut y = Vec::with_capacity(202);

    x.push(1.0e8_f64);
    y.push(1.0e8_f64);

    for k in 1..=100 {
        let v = 1.0 + f64::from(k) * 1.0e-7;

        x.push(v);
        y.push(1.0 / v);
        x.push(-v);
        y.push(1.0 / v);
    }

    x.push(-1.0e8_f64);
    y.push(1.0e8_f64);
    x.push(0.5);
    y.push(3.0);

    let d2_big = dot2(&x, &y).unwrap();

    assert!((d2_big - 1.5).abs() <= 1.0e-13, "d2_big = {d2_big}");

    // f32 Dot2 (~48-bit effective precision) on κ ≈ 2^26.
    let delta32 = 2.0_f32.powi(-13);
    let a32 = [1.0 + delta32, -1.0_f32];
    let b32 = [1.0 - delta32, 1.0_f32];
    let naive_dot32: f32 = a32.iter().zip(&b32).map(|(&u, &v)| u * v).sum();
    let d2_32 = dot2(&a32, &b32).unwrap();

    assert_eq!(naive_dot32, 0.0_f32);
    assert_eq!(d2_32, -(delta32 * delta32));

    // Empty, mismatch, and non-finite edge cases.
    assert_eq!(dot2::<f64>(&[], &[]).unwrap().to_bits(), 0);
    assert_eq!(
        dot2(&[1.0_f64], &[1.0, 2.0]),
        Err(LengthMismatch {
            expected: 1,
            actual: 2
        })
    );
    assert!(
        dot2(&[f64::INFINITY, 1.0], &[1.0, f64::NEG_INFINITY])
            .unwrap()
            .is_nan()
    );
    assert_eq!(
        dot2(&[f64::INFINITY, 1.0], &[1.0, 2.0]).unwrap(),
        f64::INFINITY
    );
}

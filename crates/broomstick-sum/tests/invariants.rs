//! Integration tests for online statistics and covariance invariants.

use broomstick_sum::{OnlineCovariance, OnlineStats};

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        let bits = (self.next_u64() >> 11) as f64 * (1.0 / (1_u64 << 53) as f64);
        2.0 * bits - 1.0
    }
}

#[test]
fn online_stats_merges_are_associative_and_order_independent_across_scales() {
    let mut rng = Rng(0x2026_1225_0000_0001);

    for (offset, scale) in [(0.0_f64, 1.0_f64), (1e9, 1.0), (0.0, 1e150), (0.0, 1e-150)] {
        let data: Vec<f64> = (0..120).map(|_| offset + rng.unit() * scale).collect();

        let single: OnlineStats<f64> = data.iter().copied().collect();

        // Split into uneven chunks, merge left-to-right and right-to-left.
        let cuts = [0, 1, 7, 19, 19, 53, 97, 120];
        let chunks: Vec<OnlineStats<f64>> = cuts
            .windows(2)
            .map(|w| data[w[0]..w[1]].iter().copied().collect())
            .collect();

        let mut forward = OnlineStats::new();

        for &chunk in &chunks {
            forward.merge(chunk);
        }

        let mut backward = OnlineStats::new();

        for &chunk in chunks.iter().rev() {
            backward.merge(chunk);
        }

        // Balanced pairwise tree merge.
        let mut tree = chunks;

        while tree.len() > 1 {
            let mut next = Vec::new();
            let mut i = 0;

            while i + 1 < tree.len() {
                let mut merged = tree[i];
                merged.merge(tree[i + 1]);
                next.push(merged);
                i += 2;
            }

            if i < tree.len() {
                next.push(tree[i]);
            }

            tree = next;
        }

        let balanced = tree[0];

        for merged in [forward, backward, balanced] {
            assert_eq!(merged.count(), single.count());
            assert_eq!(merged.min(), single.min());
            assert_eq!(merged.max(), single.max());

            let mean_tol = 1e-12 * (offset.abs() + scale);
            let sd_tol = 1e-11 * scale;

            assert!(
                (merged.mean().unwrap() - single.mean().unwrap()).abs() <= mean_tol,
                "mean drift for offset={offset:e}, scale={scale:e}"
            );
            assert!(
                (merged.std_dev().unwrap() - single.std_dev().unwrap()).abs() <= sd_tol,
                "std_dev drift for offset={offset:e}, scale={scale:e}"
            );
        }
    }
}

#[test]
fn online_covariance_merges_preserve_symmetry_and_correlation_bounds() {
    let mut rng = Rng(0x2026_1225_0000_0002);

    for (offset, scale) in [(0.0_f64, 1.0_f64), (1e8, 1.0), (0.0, 1e120)] {
        let pairs: Vec<(f64, f64)> = (0..100)
            .map(|_| {
                let x = rng.unit() * scale;
                let y = 0.7 * x + 0.3 * rng.unit() * scale;
                (offset + x, -offset + y)
            })
            .collect();

        let single: OnlineCovariance<f64> = pairs.iter().copied().collect();
        let swapped: OnlineCovariance<f64> = pairs.iter().map(|&(x, y)| (y, x)).collect();

        let mut left: OnlineCovariance<f64> = pairs[..37].iter().copied().collect();
        let right: OnlineCovariance<f64> = pairs[37..].iter().copied().collect();
        left.merge(right);

        assert_eq!(left.count(), single.count());

        let corr = single.correlation().unwrap();
        let corr_merged = left.correlation().unwrap();
        let corr_swapped = swapped.correlation().unwrap();

        assert!((-1.0..=1.0).contains(&corr));
        assert!((corr - corr_merged).abs() <= 1e-11);
        assert!((corr - corr_swapped).abs() <= 1e-12);
    }
}

#[test]
fn online_stats_edge_cases_empty_single_constant_nan_and_inf() {
    // Empty accumulator and empty + empty merge.
    let mut empty = OnlineStats::<f64>::new();
    empty.merge(OnlineStats::new());

    assert!(empty.is_empty());
    assert_eq!(empty.count(), 0);
    assert_eq!(empty.mean(), None);
    assert_eq!(empty.variance(), None);
    assert_eq!(empty.population_variance(), None);
    assert_eq!(empty.std_dev(), None);
    assert_eq!(empty.population_std_dev(), None);
    assert_eq!(empty.min(), None);
    assert_eq!(empty.max(), None);
    assert_eq!(empty.m2(), 0.0);

    // Single-element accumulator and merging with empty on both sides.
    let single: OnlineStats<f64> = [7.25].into_iter().collect();
    let mut merged_from_empty = OnlineStats::new();
    merged_from_empty.merge(single);
    merged_from_empty.merge(OnlineStats::new());

    assert_eq!(merged_from_empty.count(), 1);
    assert_eq!(merged_from_empty.mean(), Some(7.25));
    assert_eq!(merged_from_empty.variance(), None);
    assert_eq!(merged_from_empty.std_dev(), None);
    assert_eq!(merged_from_empty.population_variance(), Some(0.0));
    assert_eq!(merged_from_empty.population_std_dev(), Some(0.0));
    assert_eq!(merged_from_empty.min(), Some(7.25));
    assert_eq!(merged_from_empty.max(), Some(7.25));

    // Constant series across scales (including subnormal and huge) has exact zero variance.
    for constant in [
        0.0_f64,
        -0.0,
        f64::from_bits(1),
        0.1,
        1.0 / 3.0,
        -42.75,
        1e200,
        -1e200,
    ] {
        let stats: OnlineStats<f64> = core::iter::repeat_n(constant, 25).collect();

        assert_eq!(stats.count(), 25);
        assert_eq!(stats.mean(), Some(constant));
        assert_eq!(stats.m2(), 0.0);
        assert_eq!(stats.variance(), Some(0.0));
        assert_eq!(stats.population_variance(), Some(0.0));
        assert_eq!(stats.std_dev(), Some(0.0));
        assert_eq!(stats.population_std_dev(), Some(0.0));
        assert_eq!(stats.min(), Some(constant));
        assert_eq!(stats.max(), Some(constant));

        // Merging two constant shards also yields exact zero variance.
        let mut split_a: OnlineStats<f64> = core::iter::repeat_n(constant, 10).collect();
        let split_b: OnlineStats<f64> = core::iter::repeat_n(constant, 15).collect();
        split_a.merge(split_b);

        assert_eq!(split_a.variance(), Some(0.0));
        assert_eq!(split_a.std_dev(), Some(0.0));
    }

    // NaN propagation: first sample, middle sample, and merged from another shard.
    let nan_first: OnlineStats<f64> = [f64::NAN, 1.0, 2.0].into_iter().collect();

    assert!(nan_first.mean().unwrap().is_nan());
    assert!(nan_first.variance().unwrap().is_nan());
    assert!(nan_first.std_dev().unwrap().is_nan());
    assert!(nan_first.min().unwrap().is_nan());
    assert!(nan_first.max().unwrap().is_nan());

    let mut finite: OnlineStats<f64> = [1.0, 2.0, 3.0].into_iter().collect();
    let nan_only: OnlineStats<f64> = [f64::NAN].into_iter().collect();
    finite.merge(nan_only);

    assert!(finite.mean().unwrap().is_nan());
    assert!(finite.variance().unwrap().is_nan());
    assert!(finite.min().unwrap().is_nan());
    assert!(finite.max().unwrap().is_nan());

    // Infinity handling: single Inf, finite + Inf, and opposite Infs.
    let inf_single: OnlineStats<f64> = [f64::INFINITY].into_iter().collect();

    assert_eq!(inf_single.mean(), Some(f64::INFINITY));
    assert!(inf_single.population_variance().unwrap().is_nan());
    assert_eq!(inf_single.min(), Some(f64::INFINITY));
    assert_eq!(inf_single.max(), Some(f64::INFINITY));

    let fin_inf: OnlineStats<f64> = [1.0, 2.0, f64::INFINITY].into_iter().collect();

    assert_eq!(fin_inf.mean(), Some(f64::INFINITY));
    assert!(fin_inf.variance().unwrap().is_nan());
    assert_eq!(fin_inf.min(), Some(1.0));
    assert_eq!(fin_inf.max(), Some(f64::INFINITY));

    let opp_inf: OnlineStats<f64> = [f64::NEG_INFINITY, f64::INFINITY].into_iter().collect();

    assert!(opp_inf.mean().unwrap().is_nan());
    assert!(opp_inf.variance().unwrap().is_nan());
    assert_eq!(opp_inf.min(), Some(f64::NEG_INFINITY));
    assert_eq!(opp_inf.max(), Some(f64::INFINITY));
}

#[test]
fn online_covariance_edge_cases_empty_single_constant_nan_and_inf() {
    // Empty and single-pair behavior.
    let mut empty = OnlineCovariance::<f64>::new();
    empty.merge(OnlineCovariance::new());

    assert!(empty.is_empty());
    assert_eq!(empty.count(), 0);
    assert_eq!(empty.mean_x(), None);
    assert_eq!(empty.mean_y(), None);
    assert_eq!(empty.variance_x(), None);
    assert_eq!(empty.variance_y(), None);
    assert_eq!(empty.covariance(), None);
    assert_eq!(empty.population_covariance(), None);
    assert_eq!(empty.correlation(), None);

    let single: OnlineCovariance<f64> = [(3.0, -5.0)].into_iter().collect();

    assert_eq!(single.count(), 1);
    assert_eq!(single.mean_x(), Some(3.0));
    assert_eq!(single.mean_y(), Some(-5.0));
    assert_eq!(single.variance_x(), None);
    assert_eq!(single.variance_y(), None);
    assert_eq!(single.covariance(), None);
    assert_eq!(single.population_covariance(), Some(0.0));
    assert_eq!(single.correlation(), None);

    // Constant series in both or either coordinate -> zero variance/covariance, None correlation.
    let both_const: OnlineCovariance<f64> = core::iter::repeat_n((4.5, -2.25), 16).collect();

    assert_eq!(both_const.variance_x(), Some(0.0));
    assert_eq!(both_const.variance_y(), Some(0.0));
    assert_eq!(both_const.covariance(), Some(0.0));
    assert_eq!(both_const.population_covariance(), Some(0.0));
    assert_eq!(both_const.correlation(), None);

    let x_const: OnlineCovariance<f64> = [(2.0, 1.0), (2.0, 4.0), (2.0, 9.0)].into_iter().collect();

    assert_eq!(x_const.variance_x(), Some(0.0));
    assert_eq!(x_const.covariance(), Some(0.0));
    assert_eq!(x_const.correlation(), None);

    // NaN and Inf propagation.
    let with_nan: OnlineCovariance<f64> = [(1.0, 2.0), (f64::NAN, 3.0), (4.0, 5.0)]
        .into_iter()
        .collect();

    assert!(with_nan.mean_x().unwrap().is_nan());
    assert!(with_nan.variance_x().unwrap().is_nan());
    assert!(with_nan.covariance().unwrap().is_nan());
    assert!(with_nan.correlation().unwrap().is_nan());

    let with_inf: OnlineCovariance<f64> = [(1.0, 2.0), (2.0, f64::INFINITY)].into_iter().collect();

    assert_eq!(with_inf.mean_y(), Some(f64::INFINITY));
    assert!(with_inf.variance_y().unwrap().is_nan());
    assert!(with_inf.covariance().unwrap().is_nan());
    assert!(with_inf.correlation().unwrap().is_nan());

    let first_inf: OnlineCovariance<f64> = [(f64::INFINITY, 1.0)].into_iter().collect();

    assert!(first_inf.population_covariance().unwrap().is_nan());
}

#[cfg(feature = "serde")]
#[test]
fn online_stats_and_covariance_serialize_then_merge_invariance() {
    use broomstick_core::Scaled;
    use broomstick_sum::ScaledSum;

    let mut rng = Rng(0x2026_1225_5EED_0001);

    // OnlineStats: serialize independent shards across offsets & extreme scales,
    // deserialize, merge, and compare against single-pass reference.
    for (offset, scale) in [(0.0_f64, 1.0_f64), (1e12, 1.0), (0.0, 1e200), (0.0, 1e-200)] {
        let data: Vec<f64> = (0..180).map(|_| offset + rng.unit() * scale).collect();
        let single: OnlineStats<f64> = data.iter().copied().collect();

        let mut merged = OnlineStats::<f64>::new();

        for chunk in data.chunks(23) {
            let shard: OnlineStats<f64> = chunk.iter().copied().collect();
            let json = serde_json::to_string(&shard).unwrap();
            let restored: OnlineStats<f64> = serde_json::from_str(&json).unwrap();
            merged.merge(restored);
        }

        // Empty shard round-trip merge is an identity.
        let empty_back: OnlineStats<f64> =
            serde_json::from_str(&serde_json::to_string(&OnlineStats::<f64>::new()).unwrap())
                .unwrap();
        merged.merge(empty_back);

        // Without serde_json's `float_roundtrip` feature, JSON decimal parsing can
        // drift by 1-2 ULP on `DoubleDouble::hi` (~2 * EPSILON * offset), which
        // propagates into Chan's `other.mean - self.mean` delta on offset datasets.
        let mean_tol = 1e-12 * (offset.abs() + scale);
        let sd_tol = 1e-11 * scale + 1e-15 * offset.abs();

        assert_eq!(merged.count(), single.count());
        assert!((merged.mean().unwrap() - single.mean().unwrap()).abs() <= mean_tol);
        assert!(
            (merged.std_dev().unwrap() - single.std_dev().unwrap()).abs() <= sd_tol,
            "std_dev mismatch for offset={offset:e}, scale={scale:e}: merged={:?}, single={:?}, diff={:e}",
            merged.std_dev(),
            single.std_dev(),
            (merged.std_dev().unwrap() - single.std_dev().unwrap()).abs()
        );
        assert!(
            (merged.population_std_dev().unwrap() - single.population_std_dev().unwrap()).abs()
                <= sd_tol
        );
    }

    // f32 OnlineStats serialize-then-merge with large offset.
    let data32: Vec<f32> = (0..80)
        .map(|i| 1e6_f32 + (i as f32) * 0.25 - ((i % 5) as f32))
        .collect();
    let single32: OnlineStats<f32> = data32.iter().copied().collect();
    let mut merged32 = OnlineStats::<f32>::new();

    for chunk in data32.chunks(17) {
        let shard: OnlineStats<f32> = chunk.iter().copied().collect();
        let restored: OnlineStats<f32> =
            serde_json::from_str(&serde_json::to_string(&shard).unwrap()).unwrap();
        merged32.merge(restored);
    }

    assert_eq!(merged32.count(), single32.count());
    assert!((merged32.mean().unwrap() - single32.mean().unwrap()).abs() <= 1e-4 * 1e6);
    assert!((merged32.std_dev().unwrap() - single32.std_dev().unwrap()).abs() <= 1e-4);

    // OnlineCovariance: serialize shards across offsets and extreme scales, deserialize, merge.
    for (offset, scale) in [(0.0_f64, 1.0_f64), (1e9, 1.0), (0.0, 1e180)] {
        let pairs: Vec<(f64, f64)> = (0..150)
            .map(|_| {
                let x = rng.unit() * scale;
                let y = -0.6 * x + 0.4 * rng.unit() * scale;
                (offset + x, -offset + y)
            })
            .collect();
        let single: OnlineCovariance<f64> = pairs.iter().copied().collect();
        let mut merged = OnlineCovariance::<f64>::new();

        for chunk in pairs.chunks(19) {
            let shard: OnlineCovariance<f64> = chunk.iter().copied().collect();
            let json = serde_json::to_string(&shard).unwrap();
            let restored: OnlineCovariance<f64> = serde_json::from_str(&json).unwrap();
            merged.merge(restored);
        }

        let corr_tol = 1e-11 + 1e-15 * offset.abs() / scale;

        assert_eq!(merged.count(), single.count());
        assert!(
            (merged.mean_x().unwrap() - single.mean_x().unwrap()).abs()
                <= 1e-12 * (offset.abs() + scale)
        );
        assert!(
            (merged.mean_y().unwrap() - single.mean_y().unwrap()).abs()
                <= 1e-12 * (offset.abs() + scale)
        );
        assert!((merged.correlation().unwrap() - single.correlation().unwrap()).abs() <= corr_tol);
    }

    // ScaledSum: serialize-then-merge preserves extreme cancellation.
    let tiny = f64::from_bits(1);
    let mut left_sum = ScaledSum::<f64>::new();
    left_sum.add_product(
        Scaled::new(1.5_f64).shifted(1020),
        Scaled::new(1.5_f64).shifted(1020),
    );
    left_sum.add(Scaled::new(tiny));

    let mut right_sum = ScaledSum::<f64>::new();
    right_sum.add_product(
        Scaled::new(-1.5_f64).shifted(1020),
        Scaled::new(1.5_f64).shifted(1020),
    );

    let mut merged_sum: ScaledSum<f64> =
        serde_json::from_str(&serde_json::to_string(&left_sum).unwrap()).unwrap();
    let right_sum_back: ScaledSum<f64> =
        serde_json::from_str(&serde_json::to_string(&right_sum).unwrap()).unwrap();

    merged_sum.merge(right_sum_back);

    assert_eq!(merged_sum.total().rounded(), tiny);
}

//! Independent 140-digit oracle verification for BS07 Special Functions Tier 2,
//! `broomstick::stats` probability distributions, and QMC low-discrepancy checks.

use std::collections::BTreeMap;

use broomstick::core::special;
use broomstick::stats::qmc::{
    Halton, MAX_HALTON_DIM, MAX_SOBOL_DIM, Sobol, SobolFixed, lhs_into, lhs_samples,
};
use broomstick::stats::{
    ChiSquared, ContinuousDistribution, Exponential, FDist, LogNormal, Normal, StatsError,
    StudentT, Uniform, Weibull,
};

const SPECIAL_TIER2_ORACLE: &str = include_str!("oracles/special_tier2_f64.tsv");
const STATS_ORACLE: &str = include_str!("oracles/stats_f64.tsv");
const STATS_PHASE4_ORACLE: &str = include_str!("oracles/stats_phase4_f64.tsv");

fn ulp_distance_f64(actual: f64, expected: f64) -> u64 {
    if actual.is_nan() && expected.is_nan() {
        return 0;
    }

    if actual == expected {
        return 0;
    }

    if !actual.is_finite() || !expected.is_finite() {
        return u64::MAX;
    }

    let to_ordered = |x: f64| -> i128 {
        let bits = x.to_bits();

        if (bits >> 63) != 0 {
            -i128::from(bits & !(1_u64 << 63))
        } else {
            i128::from(bits)
        }
    };

    to_ordered(actual).abs_diff(to_ordered(expected)) as u64
}

fn eval_tier2(func: &str, n: i32, a: [f64; 4]) -> f64 {
    match func {
        "j0" => special::j0(a[0]),
        "j1" => special::j1(a[0]),
        "jn" => special::jn(n, a[0]),
        "y0" => special::y0(a[0]),
        "y1" => special::y1(a[0]),
        "yn" => special::yn(n, a[0]),
        "i0" => special::i0(a[0]),
        "i1" => special::i1(a[0]),
        "i_n" => special::i_n(n, a[0]),
        "k0" => special::k0(a[0]),
        "k1" => special::k1(a[0]),
        "kn" => special::kn(n, a[0]),
        "i0e" => special::i0e(a[0]),
        "i1e" => special::i1e(a[0]),
        "k0e" => special::k0e(a[0]),
        "k1e" => special::k1e(a[0]),
        "digamma" => special::digamma(a[0]),
        "trigamma" => special::trigamma(a[0]),
        "gammainc" => special::gammainc(a[0], a[1]),
        "gammaincc" => special::gammaincc(a[0], a[1]),
        "betainc" => special::betainc(a[0], a[1], a[2]),
        "betaincinv" => special::betaincinv(a[0], a[1], a[2]),
        "lambert_w0" => special::lambert_w0(a[0]),
        "lambert_wm1" => special::lambert_wm1(a[0]),
        "carlson_rf" => special::carlson_rf(a[0], a[1], a[2]),
        "carlson_rd" => special::carlson_rd(a[0], a[1], a[2]),
        "carlson_rj" => special::carlson_rj(a[0], a[1], a[2], a[3]),
        "ellipk" => special::ellipk(a[0]),
        "ellipe" => special::ellipe(a[0]),
        other => panic!("unknown tier2 special function: {other}"),
    }
}

#[test]
fn audit_special_tier2_against_140_digit_oracle() {
    let mut worst: BTreeMap<&str, (u64, f64)> = BTreeMap::new();
    let mut checked = 0_usize;

    for line in SPECIAL_TIER2_ORACLE.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let parts: Vec<&str> = line.split('\t').collect();
        assert_eq!(parts.len(), 7, "malformed row: {line}");

        let func = parts[0];
        let n: i32 = parts[1].parse().unwrap();
        let args = [
            f64::from_bits(u64::from_str_radix(parts[2], 16).unwrap()),
            f64::from_bits(u64::from_str_radix(parts[3], 16).unwrap()),
            f64::from_bits(u64::from_str_radix(parts[4], 16).unwrap()),
            f64::from_bits(u64::from_str_radix(parts[5], 16).unwrap()),
        ];
        let expected = f64::from_bits(u64::from_str_radix(parts[6], 16).unwrap());

        let actual = eval_tier2(func, n, args);
        let ulp = ulp_distance_f64(actual, expected);

        let entry = worst.entry(func).or_insert((0, args[0]));
        if ulp > entry.0 {
            *entry = (ulp, args[0]);
        }

        // Strict <= 4 ULP requirement across normal regimes (BS07 exit gate).
        let limit = 4_u64;
        assert!(
            ulp <= limit,
            "special::{func}(n={n}, {args:?}): got {actual:e} ({:#018x}), expected {expected:e} ({:#018x}), ulp={ulp} > {limit}",
            actual.to_bits(),
            expected.to_bits()
        );

        checked += 1;
    }

    assert!(
        checked >= 240,
        "expected >= 240 tier-2 vectors, got {checked}"
    );

    for (func, (ulp, arg0)) in &worst {
        eprintln!("tier2_f64 {func:<12} max_ulp = {ulp:<3} (worst arg0 = {arg0:e})");
    }
}

#[test]
fn audit_stats_distributions_against_140_digit_oracle() {
    let mut worst: BTreeMap<String, u64> = BTreeMap::new();
    let mut checked = 0_usize;

    for line in STATS_ORACLE.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let parts: Vec<&str> = line.split('\t').collect();
        assert_eq!(parts.len(), 6, "malformed stats row: {line}");

        let dist = parts[0];
        let op = parts[1];
        let p0 = f64::from_bits(u64::from_str_radix(parts[2], 16).unwrap());
        let p1 = f64::from_bits(u64::from_str_radix(parts[3], 16).unwrap());
        let x = f64::from_bits(u64::from_str_radix(parts[4], 16).unwrap());
        let expected = f64::from_bits(u64::from_str_radix(parts[5], 16).unwrap());

        let eval = |d: &dyn ContinuousDistribution| match op {
            "pdf" => d.pdf(x),
            "cdf" => d.cdf(x),
            "sf" => d.sf(x),
            "quantile" => d.quantile(x).unwrap(),
            other => panic!("unknown dist op: {other}"),
        };

        let actual = match dist {
            "normal" => eval(&Normal::new(p0, p1).unwrap()),
            "student_t" => eval(&StudentT::new(p0).unwrap()),
            "chi_squared" => eval(&ChiSquared::new(p0).unwrap()),
            "f_dist" => eval(&FDist::new(p0, p1).unwrap()),
            "log_normal" => eval(&LogNormal::new(p0, p1).unwrap()),
            "exponential" => eval(&Exponential::new(p0).unwrap()),
            "weibull" => eval(&Weibull::new(p0, p1).unwrap()),
            other => panic!("unknown dist: {other}"),
        };

        let ulp = ulp_distance_f64(actual, expected);
        let key = format!("{dist}::{op}");
        let entry = worst.entry(key.clone()).or_insert(0);
        if ulp > *entry {
            *entry = ulp;
        }

        let limit = match (dist, op) {
            ("chi_squared", "quantile") | ("f_dist", "quantile") | ("student_t", "quantile") => 16,
            ("student_t", "cdf") | ("student_t", "sf") | ("f_dist", "cdf") | ("f_dist", "sf") => 12,
            (_, "pdf") => 8,
            _ => 4,
        };

        assert!(
            ulp <= limit,
            "{key}(p0={p0}, p1={p1}, x={x}): got {actual:e}, expected {expected:e}, ulp={ulp} > {limit}"
        );

        checked += 1;
    }

    assert!(
        checked >= 200,
        "expected >= 200 stats vectors, got {checked}"
    );

    for (key, ulp) in &worst {
        eprintln!("stats_f64 {key:<22} max_ulp = {ulp}");
    }
}

#[test]
fn distribution_moments_errors_and_uniform_properties() {
    // Parameter validation.
    assert_eq!(Normal::new(0.0, 0.0), Err(StatsError::InvalidParameter));
    assert_eq!(StudentT::new(-1.0), Err(StatsError::InvalidParameter));
    assert_eq!(ChiSquared::new(0.0), Err(StatsError::InvalidParameter));
    assert_eq!(FDist::new(1.0, 0.0), Err(StatsError::InvalidParameter));
    assert_eq!(LogNormal::new(0.0, -0.5), Err(StatsError::InvalidParameter));
    assert_eq!(Uniform::new(2.0, 2.0), Err(StatsError::InvalidParameter));
    assert_eq!(Exponential::new(-1.0), Err(StatsError::InvalidParameter));
    assert_eq!(Weibull::new(0.0, 1.0), Err(StatsError::InvalidParameter));

    // Probability validation.
    assert_eq!(
        Normal::standard().quantile(-0.01),
        Err(StatsError::InvalidProbability)
    );
    assert_eq!(
        Normal::standard().quantile(1.01),
        Err(StatsError::InvalidProbability)
    );
    assert_eq!(
        Normal::standard().quantile(f64::NAN),
        Err(StatsError::InvalidProbability)
    );

    // Uniform exact moments & CDF/SF/quantile.
    let u = Uniform::new(-2.0, 6.0).unwrap();
    assert_eq!(u.mean(), Some(2.0));
    assert!((u.variance().unwrap() - 64.0 / 12.0).abs() < 1e-14);
    assert_eq!(u.skewness(), Some(0.0));
    assert_eq!(u.excess_kurtosis(), Some(-1.2));
    assert_eq!(u.cdf(0.0), 0.25);
    assert_eq!(u.sf(0.0), 0.75);
    assert_eq!(u.quantile(0.25).unwrap(), 0.0);

    // Student-t moment existence boundaries.
    assert_eq!(StudentT::new(1.0).unwrap().mean(), None);
    assert_eq!(StudentT::new(2.0).unwrap().variance(), None);
    assert_eq!(StudentT::new(3.0).unwrap().skewness(), None);
    assert_eq!(StudentT::new(4.0).unwrap().excess_kurtosis(), None);
    assert!((StudentT::new(6.0).unwrap().excess_kurtosis().unwrap() - 3.0).abs() < 1e-14);

    // Exponential and Weibull moments.
    let e = Exponential::new(2.0).unwrap();
    assert_eq!(e.mean(), Some(0.5));
    assert_eq!(e.variance(), Some(0.25));
    assert_eq!(e.skewness(), Some(2.0));
    assert_eq!(e.excess_kurtosis(), Some(6.0));

    // Weibull(shape=1, scale=0.5) == Exponential(rate=2.0).
    let w1 = Weibull::new(1.0, 0.5).unwrap();
    assert!((w1.mean().unwrap() - 0.5).abs() < 1e-14);
    assert!((w1.variance().unwrap() - 0.25).abs() < 1e-14);
    assert!((w1.skewness().unwrap() - 2.0).abs() < 1e-13);
    assert!((w1.excess_kurtosis().unwrap() - 6.0).abs() < 1e-12);
}

#[test]
fn qmc_sobol_1024d_halton_and_lhs_discrepancy_and_stratification() {
    // 1. Sobol 2D QMC quadrature error beats O(N^(-1/2)) Monte Carlo dramatically:
    // integrate f(x, y) = exp(x) * sin(pi * y) over [0, 1]^2 -> exact = (e - 1) * (2 / pi).
    let exact_2d = (core::f64::consts::E - 1.0) * (2.0 / core::f64::consts::PI);
    let n = 4096_usize;

    let mut sobol2 = SobolFixed::<2>::new().unwrap();
    let mut sum_unscrambled = 0.0_f64;

    for _ in 0..n {
        let [x, y] = sobol2.next_point();
        assert!((0.0..1.0).contains(&x) && (0.0..1.0).contains(&y));
        sum_unscrambled += x.exp() * (core::f64::consts::PI * y).sin();
    }

    let est_unscrambled = sum_unscrambled / (n as f64);
    assert!(
        (est_unscrambled - exact_2d).abs() < 2e-4,
        "Sobol 2D QMC error too large: est={est_unscrambled}, exact={exact_2d}"
    );

    // 2. Owen-scrambled Sobol preserves 2D dyadic stratification and removes the
    // [0, 0] boundary bias, achieving O(N^(-3/2)) convergence (< 1e-5 at N=4096).
    let mut sobol_ow = SobolFixed::<2>::with_scramble(0xDEAD_BEEF_1234_5678).unwrap();
    let mut sum_scrambled = 0.0_f64;
    let mut bins = [[0_usize; 8]; 8];

    for i in 0..n {
        let [x, y] = sobol_ow.next_point();

        if i < 64 {
            let bx = (x * 8.0) as usize;
            let by = (y * 8.0) as usize;
            bins[bx][by] += 1;
        }

        sum_scrambled += x.exp() * (core::f64::consts::PI * y).sin();
    }

    let est_scrambled = sum_scrambled / (n as f64);
    assert!(
        (est_scrambled - exact_2d).abs() < 1e-5,
        "Owen-scrambled Sobol 2D QMC error too large: est={est_scrambled}, exact={exact_2d}"
    );

    // First 64 points of a (0, 6, 2)-net place EXACTLY ONE point in each of the 64 8x8 dyadic cells!
    for (i, row) in bins.iter().enumerate() {
        for (j, &count) in row.iter().enumerate() {
            assert_eq!(
                count, 1,
                "Owen-scrambled Sobol violated (0,6,2)-net stratification at cell ({i},{j}): count={count}"
            );
        }
    }

    // 3. Gray-code fast-forward `seek` / `skip` matches sequential stepping bit-for-bit.
    let mut seq = Sobol::new(16).unwrap();
    let mut jumped = Sobol::new(16).unwrap();
    let mut p_seq = [0.0_f64; 16];
    let mut p_jump = [0.0_f64; 16];

    for _ in 0..137 {
        seq.next_into(&mut p_seq).unwrap();
    }

    jumped.seek(137);
    seq.next_into(&mut p_seq).unwrap();
    jumped.next_into(&mut p_jump).unwrap();
    assert_eq!(p_seq, p_jump);

    // 4. Full 1,024-dimensional Sobol generation and uniformity check on high dimensions.
    let mut sobol_1024 = Sobol::new(MAX_SOBOL_DIM).unwrap();
    let mut buf = vec![0.0_f64; MAX_SOBOL_DIM];
    let mut mean_last_dim = 0.0_f64;

    for _ in 0..256 {
        sobol_1024.next_into(&mut buf).unwrap();

        for &v in &buf {
            assert!((0.0..1.0).contains(&v));
        }

        mean_last_dim += buf[MAX_SOBOL_DIM - 1];
    }

    mean_last_dim /= 256.0;
    assert!(
        (mean_last_dim - 0.5).abs() < 0.02,
        "Sobol dim 1024 mean drifted from 0.5: {mean_last_dim}"
    );
    assert!(Sobol::new(MAX_SOBOL_DIM + 1).is_err());

    // 5. Halton sequence (unshifted and Cranley–Patterson shifted) up to MAX_HALTON_DIM.
    let mut halton = Halton::new(2).unwrap();
    let mut hp = [0.0_f64; 2];
    let mut h_sum = 0.0;

    for _ in 0..1024 {
        halton.next_into(&mut hp).unwrap();
        h_sum += hp[0].exp() * (core::f64::consts::PI * hp[1]).sin();
    }

    assert!((h_sum / 1024.0 - exact_2d).abs() < 2e-3);

    let mut h_shift = Halton::with_shift(MAX_HALTON_DIM, 42).unwrap();
    let mut h_big = vec![0.0_f64; MAX_HALTON_DIM];
    h_shift.next_into(&mut h_big).unwrap();
    assert!(h_big.iter().all(|&v| (0.0..1.0).contains(&v)));

    // 6. Latin Hypercube Sampling: exact 1D marginal stratification across all dimensions.
    let m = 50_usize;
    let d = 12_usize;
    let design = lhs_samples(m, d, 12345, false).unwrap();
    assert_eq!(design.len(), m * d);

    for dim in 0..d {
        let mut seen = vec![false; m];

        for i in 0..m {
            let v = design[i * d + dim];
            assert!((0.0..1.0).contains(&v));
            let stratum = (v * (m as f64)).floor() as usize;
            assert!(
                !seen[stratum],
                "LHS duplicate stratum {stratum} in dim {dim}"
            );
            seen[stratum] = true;
        }
    }

    // Zero-alloc `lhs_into` matches `lhs_samples` bit-for-bit.
    let mut perm = vec![0_usize; m];
    let mut out = vec![0.0_f64; m * d];
    lhs_into(m, d, 12345, false, &mut perm, &mut out).unwrap();
    assert_eq!(out, design);
}

#[test]
fn gpd_gev_and_clopper_pearson_match_80_digit_oracles() {
    use broomstick::stats::{Gev, Gpd, clopper_pearson};

    // GPD(loc=1.5, scale=2.0, xi=0.25) at x=3.5 and sf_quantile(1e-9).
    let gp = Gpd::new(1.5, 2.0, 0.25).unwrap();
    assert!((gp.pdf(3.5) - 0.16384).abs() <= 4.0 * f64::EPSILON);
    assert!((gp.cdf(3.5) - 0.5904).abs() <= 4.0 * f64::EPSILON);
    assert!((gp.sf(3.5) - 0.4096).abs() <= 4.0 * f64::EPSILON);
    assert!((gp.sf_quantile(1e-9).unwrap() - 1_416.123_528_031_138_2).abs() <= 1e-11);

    // GPD(loc=1.5, scale=2.0, xi=-0.2) at x=2.5 and sf_quantile(1e-6).
    let gn = Gpd::new(1.5, 2.0, -0.2).unwrap();
    assert!((gn.pdf(2.5) - 0.32805).abs() <= 4.0 * f64::EPSILON);
    assert!((gn.cdf(2.5) - 0.40951).abs() <= 4.0 * f64::EPSILON);
    assert!((gn.sf(2.5) - 0.59049).abs() <= 4.0 * f64::EPSILON);
    assert!((gn.sf_quantile(1e-6).unwrap() - 10.869_042_655_519_808).abs() <= 1e-13);

    // GEV(loc=10.0, scale=2.5, xi=0.2) at x=15.0 and sf_quantile(1e-9).
    let evp = Gev::new(10.0, 2.5, 0.2).unwrap();
    assert!((evp.pdf(15.0) - 0.044_110_449_094_223_53).abs() <= 4.0 * f64::EPSILON);
    assert!((evp.cdf(15.0) - 0.830_328_036_077_808_6).abs() <= 4.0 * f64::EPSILON);
    assert!((evp.sf(15.0) - 0.169_671_963_922_191_42).abs() <= 4.0 * f64::EPSILON);
    assert!((evp.sf_quantile(1e-9).unwrap() - 786.196_680_521_372).abs() <= 1e-11);

    // GEV(loc=10.0, scale=2.5, xi=-0.15) at x=12.0 and sf_quantile(1e-6).
    let evn = Gev::new(10.0, 2.5, -0.15).unwrap();
    assert!((evn.pdf(12.0) - 0.126_546_442_461_365_84).abs() <= 4.0 * f64::EPSILON);
    assert!((evn.cdf(12.0) - 0.652_812_017_061_400_4).abs() <= 4.0 * f64::EPSILON);
    assert!((evn.sf(12.0) - 0.347_187_982_938_599_65).abs() <= 4.0 * f64::EPSILON);
    assert!((evn.sf_quantile(1e-6).unwrap() - 24.568_457_489_643_972).abs() <= 1e-12);

    // Clopper–Pearson exact 95% confidence interval for k = 0, n = 100 and k = 7, n = 20.
    let cp0 = clopper_pearson(0, 100, 0.95).unwrap();
    assert_eq!(cp0.lower, 0.0);
    assert!((cp0.upper - 0.036_216_692_645_176_42).abs() <= 1e-14);

    let cp7 = clopper_pearson(7, 20, 0.95).unwrap();
    assert!((cp7.lower - 0.153_909_204_784_541_15).abs() <= 1e-13);
    assert!((cp7.upper - 0.592_188_534_532_828_2).abs() <= 1e-13);
}

#[test]
fn audit_phase4_distributions_against_140_digit_oracle() {
    use broomstick::stats::{
        Beta, Binomial, Cauchy, DiscreteDistribution, Gamma, Geometric, Laplace, NegativeBinomial,
        Poisson,
    };

    let mut checked = 0_usize;

    for line in STATS_PHASE4_ORACLE.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let parts: Vec<&str> = line.split('\t').collect();
        assert_eq!(parts.len(), 6, "malformed row: {line}");

        let dist = parts[0];
        let op = parts[1];
        let p1 = f64::from_bits(u64::from_str_radix(parts[2], 16).unwrap());
        let p2 = f64::from_bits(u64::from_str_radix(parts[3], 16).unwrap());
        let arg = f64::from_bits(u64::from_str_radix(parts[4], 16).unwrap());
        let expected = f64::from_bits(u64::from_str_radix(parts[5], 16).unwrap());

        let actual = match (dist, op) {
            ("beta", "ln_pdf") => Beta::new(p1, p2).unwrap().ln_pdf(arg),
            ("beta", "pdf") => Beta::new(p1, p2).unwrap().pdf(arg),
            ("beta", "cdf") => Beta::new(p1, p2).unwrap().cdf(arg),
            ("beta", "sf") => Beta::new(p1, p2).unwrap().sf(arg),
            ("beta", "quantile") => Beta::new(p1, p2).unwrap().quantile(arg).unwrap(),

            ("gamma", "ln_pdf") => Gamma::new(p1, p2).unwrap().ln_pdf(arg),
            ("gamma", "pdf") => Gamma::new(p1, p2).unwrap().pdf(arg),
            ("gamma", "cdf") => Gamma::new(p1, p2).unwrap().cdf(arg),
            ("gamma", "sf") => Gamma::new(p1, p2).unwrap().sf(arg),
            ("gamma", "quantile") => Gamma::new(p1, p2).unwrap().quantile(arg).unwrap(),

            ("cauchy", "ln_pdf") => Cauchy::new(p1, p2).unwrap().ln_pdf(arg),
            ("cauchy", "pdf") => Cauchy::new(p1, p2).unwrap().pdf(arg),
            ("cauchy", "cdf") => Cauchy::new(p1, p2).unwrap().cdf(arg),
            ("cauchy", "sf") => Cauchy::new(p1, p2).unwrap().sf(arg),
            ("cauchy", "quantile") => Cauchy::new(p1, p2).unwrap().quantile(arg).unwrap(),

            ("laplace", "ln_pdf") => Laplace::new(p1, p2).unwrap().ln_pdf(arg),
            ("laplace", "pdf") => Laplace::new(p1, p2).unwrap().pdf(arg),
            ("laplace", "cdf") => Laplace::new(p1, p2).unwrap().cdf(arg),
            ("laplace", "sf") => Laplace::new(p1, p2).unwrap().sf(arg),
            ("laplace", "quantile") => Laplace::new(p1, p2).unwrap().quantile(arg).unwrap(),

            ("binomial", "pmf") => Binomial::new(p1 as u64, p2).unwrap().pmf(arg as u64),
            ("binomial", "cdf") => Binomial::new(p1 as u64, p2).unwrap().cdf(arg as u64),
            ("binomial", "sf") => Binomial::new(p1 as u64, p2).unwrap().sf(arg as u64),

            ("poisson", "pmf") => Poisson::new(p1).unwrap().pmf(arg as u64),
            ("poisson", "cdf") => Poisson::new(p1).unwrap().cdf(arg as u64),
            ("poisson", "sf") => Poisson::new(p1).unwrap().sf(arg as u64),

            ("geometric", "pmf") => Geometric::new(p1).unwrap().pmf(arg as u64),
            ("geometric", "cdf") => Geometric::new(p1).unwrap().cdf(arg as u64),
            ("geometric", "sf") => Geometric::new(p1).unwrap().sf(arg as u64),

            ("negbin", "pmf") => NegativeBinomial::new(p1, p2).unwrap().pmf(arg as u64),
            ("negbin", "cdf") => NegativeBinomial::new(p1, p2).unwrap().cdf(arg as u64),
            ("negbin", "sf") => NegativeBinomial::new(p1, p2).unwrap().sf(arg as u64),

            other => panic!("unexpected phase4 oracle entry: {other:?}"),
        };

        let ulp = ulp_distance_f64(actual, expected);
        assert!(
            ulp <= 4,
            "{dist}::{op}(p1={p1}, p2={p2}, arg={arg}): got {actual:e}, expected {expected:e}, ulp={ulp} > 4"
        );
        checked += 1;
    }

    assert!(
        checked >= 340,
        "expected >= 340 phase4 oracle checks, got {checked}"
    );
}

//! BS37 exit-gate verification suite for `broomstick-stats`:
//! - Random123 KAT vectors for `Philox4x32` & `Philox4x64`, stream splitting,
//!   `Sfc64`, `SplitMix64`, and exact 256-layer `Ziggurat` normal & exponential
//!   samplers (moments + KS test).
//! - Analytical `FORM` (`HLRF`, `iHLRF`, Nataf/Rosenblatt independent marginals)
//!   and `SORM` (Breitung + Hohenbichler–Rackwitz) benchmarks at `4σ–6σ`.
//! - Streaming statistics: `TDigest`, `OnlineHigherMoments`, `DualDirac`, and
//!   `AllanDeviation`.
//! - Stochastic processes: `BrownianBridge`, `BrownianBridgeQueue`,
//!   `VossMcCartney`, and `KasdinFilter` ($1/f$ and $1/f^2$ PSD slopes).
//! - Counting-allocator `alloc_count == 0` verification across all zero-alloc
//!   warm paths.

#![cfg(feature = "std")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::f64::consts::{PI, TAU};
use std::hint::black_box;

use broomstick_core::special::normal_cdf;
use broomstick_stats::{
    AllanDeviation, BrownianBridge, BrownianBridgeQueue, ContinuousDistribution, DualDirac,
    Exponential, FormOptions, KasdinFilter, LogNormal, Normal, OnlineHigherMoments, Philox4x32,
    Philox4x64, RngCore, Sfc64, SplitMix64, TDigest, VossMcCartney, Ziggurat, form_hlrf,
    form_ihlrf, form_ihlrf_independent, ks_test_normal, philox4x32_10, philox4x64_10,
    sorm_breitung, sorm_breitung_fd, u_to_x_independent,
};

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

#[inline]
fn record_alloc() {
    let _ = TRACKING.try_with(|tracking| {
        if tracking.get() {
            let _ = ALLOC_COUNT.try_with(|count| count.set(count.get() + 1));
        }
    });
}

// SAFETY: Delegates directly to `std::alloc::System` while tracking thread-local allocations.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY: Caller upholds `GlobalAlloc::alloc` preconditions.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY: Caller upholds `GlobalAlloc::alloc_zeroed` preconditions.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        // SAFETY: Caller upholds `GlobalAlloc::realloc` preconditions.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Caller upholds `GlobalAlloc::dealloc` preconditions.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

struct TrackingGuard;

impl Drop for TrackingGuard {
    fn drop(&mut self) {
        TRACKING.with(|t| t.set(false));
    }
}

fn assert_zero_allocs<R>(label: &str, f: impl FnOnce() -> R) -> R {
    ALLOC_COUNT.with(|c| c.set(0));
    TRACKING.with(|t| t.set(true));
    let guard = TrackingGuard;
    let out = f();
    let count = ALLOC_COUNT.with(Cell::get);
    drop(guard);

    assert_eq!(
        count, 0,
        "warm loop `{label}` performed {count} unexpected heap allocation(s)"
    );

    out
}

// ============================================================================
// 1. Random123 KAT Vectors, Stream Splitting, Sfc64, SplitMix64, Ziggurat
// ============================================================================

fn draw_generic_unit<R: RngCore>(rng: &mut R) -> f64 {
    rng.next_f64_unit()
}

#[test]
fn philox_random123_kat_and_stream_operations() {
    // Official Random123 kat_vectors for philox4x32-10: zero, all-ones, pi.
    let kat32_zero = [0x6627_E8D5, 0xE169_C58D, 0xBC57_AC4C, 0x9B00_DBD8];
    let kat32_ff = [0x408F_276D, 0x41C8_3B0E, 0xA20B_C7C6, 0x6D54_51FD];
    let kat32_pi = [0xD16C_FE09, 0x94FD_CCEB, 0x5001_E420, 0x2412_6EA1];

    assert_eq!(philox4x32_10([0; 4], [0; 2]), kat32_zero);
    assert_eq!(philox4x32_10([u32::MAX; 4], [u32::MAX; 2]), kat32_ff);
    assert_eq!(
        philox4x32_10(
            [0x243F_6A88, 0x85A3_08D3, 0x1319_8A2E, 0x0370_7344],
            [0xA409_3822, 0x299F_31D0],
        ),
        kat32_pi
    );

    // Stateful Philox4x32 stream matches stateless blocks and O(1) jump_to.
    let mut p32 = Philox4x32::new([0, 0], [0, 0, 0, 0]);
    let w0 = p32.next_u32();
    let w1 = p32.next_u32();
    let w2 = p32.next_u32();
    let w3 = p32.next_u32();

    assert_eq!([w0, w1, w2, w3], kat32_zero);
    assert_eq!(p32.counter(), [1, 0, 0, 0]);

    p32.jump_to([0, 0, 0, 0]);
    assert_eq!(p32.next_u32(), kat32_zero[0]);

    // Official Random123 kat_vectors for philox4x64-10: zero, all-ones, pi.
    let kat64_zero = [
        0x1655_4D9E_CA36_314C,
        0xDB20_FE9D_672D_0FDC,
        0xD7E7_72CE_E186_176B,
        0x7E68_B68A_EC7B_A23B,
    ];
    let kat64_ff = [
        0x87B0_92C3_013F_E90B,
        0x438C_3C67_BE8D_0224,
        0x9CC7_D7C6_9CD7_77B6,
        0xA09C_AEBF_594F_0BA0,
    ];
    let kat64_pi = [
        0xA528_F454_03E6_1D95,
        0x38C7_2DBD_566E_9788,
        0xA5A1_610E_72FD_18B5,
        0x57BD_43B5_E52B_7FE6,
    ];

    assert_eq!(philox4x64_10([0; 4], [0; 2]), kat64_zero);
    assert_eq!(philox4x64_10([u64::MAX; 4], [u64::MAX; 2]), kat64_ff);
    assert_eq!(
        philox4x64_10(
            [
                0x243F_6A88_85A3_08D3,
                0x1319_8A2E_0370_7344,
                0xA409_3822_299F_31D0,
                0x082E_FA98_EC4E_6C89,
            ],
            [0x4528_21E6_38D0_1377, 0xBE54_66CF_34E9_0C6C],
        ),
        kat64_pi
    );

    let mut p64 = Philox4x64::new([0, 0], [0, 0, 0, 0]);
    let q = [
        p64.next_u64(),
        p64.next_u64(),
        p64.next_u64(),
        p64.next_u64(),
    ];

    assert_eq!(q, kat64_zero);

    // Stream-splitting independence across child streams.
    let parent = Philox4x64::from_seed(0x1234_5678_9ABC_DEF0);
    let mut s0 = parent.split(0);
    let mut s1 = parent.split(1);
    let s2 = parent.split(2);

    assert_ne!(s0.key(), s1.key());
    assert_ne!(s1.key(), s2.key());
    assert_ne!(s0.key(), parent.key());

    let n = 40_000_usize;
    let mut cov_01 = 0.0_f64;

    for _ in 0..n {
        let a = draw_generic_unit(&mut s0) - 0.5;
        let b = draw_generic_unit(&mut s1) - 0.5;
        cov_01 += a * b;
    }

    let corr_01 = (cov_01 / (n as f64)) / (1.0 / 12.0);
    assert!(
        corr_01.abs() < 0.02,
        "split streams should be uncorrelated, got corr = {corr_01}"
    );
}

#[test]
fn sfc64_splitmix64_and_ziggurat_distribution_accuracy() {
    // 1. Sfc64 and SplitMix64 uniform moments & bounds.
    let mut sfc = Sfc64::new(42);
    let mut sm = SplitMix64::new(42);
    let mut m_sfc = OnlineHigherMoments::new();
    let mut m_sm = OnlineHigherMoments::new();

    for _ in 0..100_000 {
        let u1 = sfc.next_f64_unit();
        let u2 = sm.next_f64_open();
        let f32_u = sfc.next_f32_unit();

        assert!((0.0..1.0).contains(&u1));
        assert!(u2 > 0.0 && u2 < 1.0);
        assert!((0.0..1.0).contains(&f32_u));

        m_sfc.push(u1);
        m_sm.push(u2);
    }

    assert!((m_sfc.mean().unwrap() - 0.5).abs() < 0.005);
    assert!((m_sfc.variance().unwrap() - 1.0 / 12.0).abs() < 0.002);
    assert!((m_sm.mean().unwrap() - 0.5).abs() < 0.005);
    assert!((m_sm.variance().unwrap() - 1.0 / 12.0).abs() < 0.002);

    // 2. Ziggurat N(0, 1): moments, tail frequency, and Kolmogorov–Smirnov test.
    let mut rng = Philox4x64::from_seed(0xB537_0001);
    let n_norm = 200_000_usize;
    let mut norm_moments = OnlineHigherMoments::new();
    let mut tail_hits = 0_usize;
    let mut ks_sample = Vec::with_capacity(4_096);

    for i in 0..n_norm {
        let z = Ziggurat::sample_normal(&mut rng);
        norm_moments.push(z);

        if z.abs() > 3.654_152_885_361_009 {
            tail_hits += 1;
        }

        if i < 4_096 {
            ks_sample.push(z);
        }
    }

    assert!(norm_moments.mean().unwrap().abs() < 0.01);
    assert!((norm_moments.variance().unwrap() - 1.0).abs() < 0.01);
    assert!(norm_moments.skewness().unwrap().abs() < 0.02);
    assert!(norm_moments.excess_kurtosis().unwrap().abs() < 0.05);

    // Expected two-sided tail probability P(|Z| > R) = 2 * Phi(-R) ≈ 2.58e-4 -> ~51.6 hits in 200k.
    let expected_hits = (n_norm as f64) * 2.0 * normal_cdf(-3.654_152_885_361_009);
    assert!(
        ((tail_hits as f64) - expected_hits).abs() < 4.5 * expected_hits.sqrt(),
        "tail_hits={tail_hits}, expected={expected_hits:.2}"
    );

    let ks = ks_test_normal(&ks_sample, Normal::standard()).unwrap();
    assert!(
        ks.p_value > 0.05,
        "Ziggurat normal failed KS test: stat={}, p={}",
        ks.statistic,
        ks.p_value
    );

    // 3. Ziggurat Exp(1): moments, positivity, and empirical KS distance.
    let n_exp = 200_000_usize;
    let mut exp_moments = OnlineHigherMoments::new();
    let mut exp_ks = Vec::with_capacity(4_096);

    for i in 0..n_exp {
        let e = Ziggurat::sample_exponential(&mut rng);
        assert!(e >= 0.0 && e.is_finite());
        exp_moments.push(e);

        if i < 4_096 {
            exp_ks.push(e);
        }
    }

    assert!((exp_moments.mean().unwrap() - 1.0).abs() < 0.01);
    assert!((exp_moments.variance().unwrap() - 1.0).abs() < 0.02);
    assert!((exp_moments.skewness().unwrap() - 2.0).abs() < 0.06);
    assert!((exp_moments.excess_kurtosis().unwrap() - 6.0).abs() < 0.35);

    exp_ks.sort_by(f64::total_cmp);
    let exp_dist = Exponential::new(1.0).unwrap();
    let mut d_max = 0.0_f64;
    let m = exp_ks.len() as f64;

    for (idx, &v) in exp_ks.iter().enumerate() {
        let f = exp_dist.cdf(v);
        let d_hi = ((idx + 1) as f64 / m - f).abs();
        let d_lo = (f - (idx as f64) / m).abs();
        d_max = d_max.max(d_hi).max(d_lo);
    }

    // 99% KS critical threshold is 1.63 / sqrt(4096) ≈ 0.0255.
    assert!(
        d_max < 0.0255,
        "Ziggurat exponential KS statistic too large: {d_max}"
    );
}

// ============================================================================
// 2. FORM / SORM Analytical Benchmarks at 4σ–6σ
// ============================================================================

#[test]
fn form_and_sorm_match_analytical_4sigma_to_6sigma_benchmarks() {
    let opts = FormOptions::default().with_tol_g(1e-12).with_tol_u(1e-12);

    // 1. Exact 6σ linear limit state: g(u) = 6.0 - 0.6*u0 - 0.8*u1.
    let linear = |u: &[f64], grad: &mut [f64]| -> f64 {
        grad[0] = -0.6;
        grad[1] = -0.8;
        6.0 - 0.6 * u[0] - 0.8 * u[1]
    };

    let rep_hlrf = form_hlrf(&[0.0, 0.0], linear, opts).unwrap();
    let rep_ihlrf = form_ihlrf(&[0.0, 0.0], linear, opts).unwrap();

    for rep in [&rep_hlrf, &rep_ihlrf] {
        assert!(rep.converged);
        assert!((rep.beta - 6.0).abs() < 1e-12);
        assert!((rep.u_star[0] - 3.6).abs() < 1e-12);
        assert!((rep.u_star[1] - 4.8).abs() < 1e-12);
        assert!((rep.alpha[0] - 0.6).abs() < 1e-12);
        assert!((rep.alpha[1] - 0.8).abs() < 1e-12);
        assert!((rep.importance[0] - 0.36).abs() < 1e-12);
        assert!((rep.importance[1] - 0.64).abs() < 1e-12);
        assert!((rep.failure_prob - normal_cdf(-6.0)).abs() < 1e-18);
    }

    let sorm_lin = sorm_breitung(&rep_ihlrf, &[-0.6, -0.8], &[0.0; 4]).unwrap();
    assert!(sorm_lin.curvatures[0].abs() < 1e-13);
    assert!((sorm_lin.breitung_prob - rep_ihlrf.failure_prob).abs() < 1e-18);
    assert!((sorm_lin.hohenbichler_rackwitz_prob - rep_ihlrf.failure_prob).abs() < 1e-18);

    // 2. Curved 3D parabolic limit state rotated into a general direction:
    //    In rotated frame y = Q u: g(y) = beta0 - y_2 + (c / 2) * (y_0^2 + y_1^2),
    //    with beta0 = 5.0 and c = 0.25.
    //    Exact failure probability:
    //    P_f = int_0^inf 0.5 * exp(-r/2) * Phi(-beta0 - (c/2)*r) dr (since y_0^2 + y_1^2 ~ chi2(2) = Exp(1/2)).
    let beta0 = 5.0_f64;
    let curv = 0.25_f64;

    // Orthonormal 3×3 rotation Q (non-axis-aligned direction!).
    let q0 = [1.0 / 2.0_f64.sqrt(), -1.0 / 2.0_f64.sqrt(), 0.0];
    let q1 = [
        1.0 / 6.0_f64.sqrt(),
        1.0 / 6.0_f64.sqrt(),
        -2.0 / 6.0_f64.sqrt(),
    ];
    let q2 = [
        1.0 / 3.0_f64.sqrt(),
        1.0 / 3.0_f64.sqrt(),
        1.0 / 3.0_f64.sqrt(),
    ];

    let dot3 = |a: [f64; 3], b: &[f64]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

    let parabolic = |u: &[f64], grad: &mut [f64]| -> f64 {
        let y0 = dot3(q0, u);
        let y1 = dot3(q1, u);
        let y2 = dot3(q2, u);

        for i in 0..3 {
            grad[i] = curv * (y0 * q0[i] + y1 * q1[i]) - q2[i];
        }

        beta0 - y2 + 0.5 * curv * (y0 * y0 + y1 * y1)
    };

    let form_par = form_ihlrf(&[0.5, -0.3, 0.2], parabolic, opts).unwrap();
    assert!(form_par.converged);
    assert!((form_par.beta - beta0).abs() < 1e-10);

    // Analytical Hessian H = c * (q0 q0^T + q1 q1^T).
    let mut grad_star = [0.0_f64; 3];
    let _ = parabolic(&form_par.u_star, &mut grad_star);
    let mut hess = [0.0_f64; 9];

    for i in 0..3 {
        for j in 0..3 {
            hess[i * 3 + j] = curv * (q0[i] * q0[j] + q1[i] * q1[j]);
        }
    }

    let sorm_exact_h = sorm_breitung(&form_par, &grad_star, &hess).unwrap();
    let sorm_fd = sorm_breitung_fd(&form_par, parabolic, 1e-5).unwrap();

    // Principal curvatures must both equal +curv = +0.25!
    assert_eq!(sorm_exact_h.curvatures.len(), 2);
    assert!((sorm_exact_h.curvatures[0] - curv).abs() < 1e-11);
    assert!((sorm_exact_h.curvatures[1] - curv).abs() < 1e-11);
    assert!((sorm_fd.breitung_prob - sorm_exact_h.breitung_prob).abs() < 1e-14);

    // Compute exact 1D reference integral via high-order composite Simpson over r in [0, 80].
    let n_int = 4_000_usize;
    let r_max = 80.0_f64;
    let dr = r_max / (n_int as f64);
    let integrand = |r: f64| 0.5 * (-0.5 * r).exp() * normal_cdf(-beta0 - 0.5 * curv * r);
    let mut exact_pf = integrand(0.0) + integrand(r_max);

    for i in 1..n_int {
        let w = if i % 2 == 0 { 2.0 } else { 4.0 };
        exact_pf += w * integrand((i as f64) * dr);
    }

    exact_pf *= dr / 3.0;

    let form_rel_err = ((form_par.failure_prob - exact_pf) / exact_pf).abs();
    let breitung_rel_err = ((sorm_exact_h.breitung_prob - exact_pf) / exact_pf).abs();
    let hr_rel_err = ((sorm_exact_h.hohenbichler_rackwitz_prob - exact_pf) / exact_pf).abs();

    assert!(
        form_rel_err > 1.0,
        "FORM should significantly overestimate curved 5σ Pf (rel_err={form_rel_err})"
    );
    assert!(
        breitung_rel_err < 0.08,
        "Breitung SORM error too large: {breitung_rel_err}"
    );
    assert!(
        hr_rel_err < breitung_rel_err && hr_rel_err < 0.015,
        "Hohenbichler–Rackwitz should improve on Breitung: hr={hr_rel_err}, breitung={breitung_rel_err}"
    );

    // 3. Independent non-normal marginals via Rosenblatt / Nataf transform:
    //    R ~ LogNormal(mu_r, s_r), S ~ LogNormal(mu_s, s_s), g(R, S) = R - S.
    //    Exact beta = (mu_r - mu_s) / sqrt(s_r^2 + s_s^2)!
    let r_dist = LogNormal::new(2.0, 0.25).unwrap();
    let s_dist = LogNormal::new(0.5, 0.20).unwrap();
    let marginals: [&dyn ContinuousDistribution; 2] = [&r_dist, &s_dist];

    let rep_ind = form_ihlrf_independent(
        &[0.0, 0.0],
        &marginals,
        |x, gx| {
            gx[0] = 1.0;
            gx[1] = -1.0;
            x[0] - x[1]
        },
        opts,
    )
    .unwrap();

    let expected_beta = (2.0 - 0.5) / (0.25_f64.hypot(0.20));
    assert!(rep_ind.converged);
    assert!(
        (rep_ind.beta - expected_beta).abs() < 1e-9,
        "got beta={}, expected={expected_beta}",
        rep_ind.beta
    );

    let x_star = u_to_x_independent(&rep_ind.u_star, &marginals).unwrap();
    assert!((x_star[0] - x_star[1]).abs() < 1e-8);
}

// ============================================================================
// 3. TDigest, OnlineHigherMoments, DualDirac, AllanDeviation
// ============================================================================

#[test]
fn streaming_tdigest_moments_dual_dirac_and_allan() {
    let mut rng = Philox4x64::from_seed(0x57EA_AA01);

    // 1. TDigest quantile accuracy across Gaussian, exponential, and bimodal data.
    let mut td_norm = TDigest::new(200.0).unwrap();
    let mut td_exp = TDigest::new(200.0).unwrap();
    let mut td_bi = TDigest::new(200.0).unwrap();

    let n = 80_000_usize;
    let mut norm_exact = Vec::with_capacity(n);
    let mut exp_exact = Vec::with_capacity(n);
    let mut bi_exact = Vec::with_capacity(n);

    for i in 0..n {
        let z = Ziggurat::sample_normal(&mut rng);
        let e = Ziggurat::sample_exponential(&mut rng);
        let b = if i % 2 == 0 { -4.0 + z } else { 4.0 + z };

        td_norm.add(z);
        td_exp.add(e);
        td_bi.add(b);
        norm_exact.push(z);
        exp_exact.push(e);
        bi_exact.push(b);
    }

    norm_exact.sort_by(f64::total_cmp);
    exp_exact.sort_by(f64::total_cmp);
    bi_exact.sort_by(f64::total_cmp);

    let std_norm = Normal::standard();
    let exp_dist = Exponential::new(1.0).unwrap();

    for q in [0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999] {
        let idx = (q * ((n - 1) as f64)) as usize;

        let est_n = td_norm.quantile(q).unwrap();
        let emp_n = norm_exact[idx];
        let true_n = std_norm.quantile(q).unwrap();
        let cdf_n = td_norm.cdf(emp_n).unwrap();
        assert!(
            (est_n - emp_n).abs() < 0.06,
            "TDigest normal approx err at q={q}: est={est_n}, emp={emp_n}"
        );
        assert!(
            (cdf_n - q).abs() < 0.005,
            "TDigest normal rank err at q={q}: cdf={cdf_n}"
        );
        assert!(
            (est_n - true_n).abs() < 0.14,
            "TDigest normal vs theory at q={q}: est={est_n}, true={true_n}"
        );

        let est_e = td_exp.quantile(q).unwrap();
        let emp_e = exp_exact[idx];
        let true_e = exp_dist.quantile(q).unwrap();
        assert!(
            (est_e - emp_e).abs() < 0.05 * (1.0 + emp_e),
            "TDigest exp approx err at q={q}: est={est_e}, emp={emp_e}"
        );
        assert!(
            (est_e - true_e).abs() < 0.15 * (1.0 + true_e),
            "TDigest exp vs theory at q={q}: est={est_e}, true={true_e}"
        );
    }

    for q in [0.01, 0.25, 0.5, 0.75, 0.99] {
        let est = td_bi.quantile(q).unwrap();
        let exact = bi_exact[(q * ((n - 1) as f64)) as usize];
        let cdf_est = td_bi.cdf(exact).unwrap();

        assert!(
            (cdf_est - q).abs() < 0.005,
            "TDigest bimodal rank err at q={q}: cdf={cdf_est}"
        );

        let x_tol = if (q - 0.5).abs() < 1e-12 { 0.5 } else { 0.06 };
        assert!(
            (est - exact).abs() < x_tol,
            "TDigest bimodal q={q}: est={est}, exact={exact}"
        );
    }

    // 2. OnlineHigherMoments merge invariance.
    let mut single = OnlineHigherMoments::new();
    let mut chunks = [OnlineHigherMoments::new(); 4];
    let split_pts = [0, 1_111, 3_777, 7_200, 10_000];

    for idx in 0..10_000_usize {
        let v = 100.0
            + 3.5 * Ziggurat::sample_normal(&mut rng)
            + 0.4 * Ziggurat::sample_exponential(&mut rng);
        single.push(v);

        let bucket = (0..4)
            .find(|&b| idx >= split_pts[b] && idx < split_pts[b + 1])
            .unwrap();
        chunks[bucket].push(v);
    }

    let merged_lr = chunks[0]
        .merge(&chunks[1])
        .merge(&chunks[2])
        .merge(&chunks[3]);
    let merged_tree = chunks[0]
        .merge(&chunks[2])
        .merge(&chunks[1].merge(&chunks[3]));

    for merged in [merged_lr, merged_tree] {
        assert_eq!(merged.count(), single.count());
        assert_eq!(merged.min(), single.min());
        assert_eq!(merged.max(), single.max());
        assert!((merged.mean().unwrap() - single.mean().unwrap()).abs() < 1e-11);
        assert!((merged.variance().unwrap() - single.variance().unwrap()).abs() < 1e-10);
        assert!((merged.skewness().unwrap() - single.skewness().unwrap()).abs() < 1e-10);
        assert!(
            (merged.excess_kurtosis().unwrap() - single.excess_kurtosis().unwrap()).abs() < 1e-9
        );
    }

    // 3. DualDirac exact recovery from tail quantiles & empirical samples.
    let true_dd = DualDirac::new(-7.5, 7.5, 1.8).unwrap();
    let mut left_pts = Vec::new();
    let mut right_pts = Vec::new();

    for k in 0..8 {
        let t_l = -10.0 - 0.9 * (k as f64);
        let t_r = 10.0 + 0.9 * (k as f64);
        left_pts.push((t_l, true_dd.cdf(t_l)));
        right_pts.push((t_r, true_dd.sf(t_r)));
    }

    let fit_exact = DualDirac::from_tail_quantiles(&left_pts, &right_pts).unwrap();
    assert!((fit_exact.rj_rms - 1.8).abs() < 1e-10);
    assert!((fit_exact.dj_pp - 15.0).abs() < 1e-10);

    let tj_1e12 = fit_exact.tj_at_ber(1e-12).unwrap();
    let expected_tj = 15.0 + 2.0 * DualDirac::q_factor(1e-12).unwrap() * 1.8;
    assert!((tj_1e12 - expected_tj).abs() < 1e-9);
    assert!((2.0 * DualDirac::q_factor(1e-12).unwrap() - 14.068_967).abs() < 1e-4);

    // Empirical sample & histogram recovery on 120,000 synthetic Dual-Dirac draws.
    let n_dd = 120_000_usize;
    let mut samples = Vec::with_capacity(n_dd);

    for i in 0..n_dd {
        let center = if i % 2 == 0 { -7.5 } else { 7.5 };
        samples.push(center + 1.8 * Ziggurat::sample_normal(&mut rng));
    }

    samples.sort_by(f64::total_cmp);
    let fit_samples = DualDirac::from_sorted_samples(&samples).unwrap();
    assert!(
        (fit_samples.rj_rms - 1.8).abs() < 0.08,
        "rj_rms={}",
        fit_samples.rj_rms
    );
    assert!(
        (fit_samples.dj_pp - 15.0).abs() < 0.4,
        "dj_pp={}",
        fit_samples.dj_pp
    );

    // 4. AllanDeviation: white-frequency noise τ^{-1/2} slope + phase/freq parity.
    let n_freq = 32_768_usize;
    let tau0 = 0.01_f64;
    let sigma_y = 2.5e-9_f64;
    let mut freq = Vec::with_capacity(n_freq);
    let mut phase = Vec::with_capacity(n_freq + 1);
    phase.push(0.0);

    for _ in 0..n_freq {
        let y = sigma_y * Ziggurat::sample_normal(&mut rng);
        freq.push(y);
        phase.push(phase.last().unwrap() + tau0 * y);
    }

    let strides = [1_usize, 2, 4, 8, 16, 32, 64];
    let mut log_tau = Vec::new();
    let mut log_dev = Vec::new();

    for &m in &strides {
        let pt_f = AllanDeviation::overlapping_from_frequency(&freq, tau0, m).unwrap();
        let pt_p = AllanDeviation::overlapping_from_phase(&phase, tau0, m).unwrap();
        assert!(
            ((pt_f.deviation - pt_p.deviation) / pt_f.deviation).abs() < 1e-11,
            "phase vs frequency ODEV mismatch at m={m}"
        );

        let mpt_f = AllanDeviation::modified_from_frequency(&freq, tau0, m).unwrap();
        let mpt_p = AllanDeviation::modified_from_phase(&phase, tau0, m).unwrap();
        assert!(
            ((mpt_f.deviation - mpt_p.deviation) / mpt_f.deviation).abs() < 1e-11,
            "phase vs frequency MDEV mismatch at m={m}"
        );

        log_tau.push(pt_f.tau.ln());
        log_dev.push(pt_f.deviation.ln());
    }

    let slope = linear_slope(&log_tau, &log_dev);
    assert!(
        (slope + 0.5).abs() < 0.05,
        "white frequency noise ODEV slope should be -0.5, got {slope}"
    );
}

// ============================================================================
// 4. BrownianBridge, VossMcCartney (1/f), KasdinFilter (1/f & 1/f^2)
// ============================================================================

#[test]
fn brownian_bridge_and_colored_noise_psd_slopes() {
    let mut rng = Philox4x64::from_seed(0xC010_0E01);

    // 1. BrownianBridge exact conditional mean & variance at asymmetric t = 0.25 on [0, 1].
    let (mean_th, var_th) = BrownianBridge::conditional_params(0.0, 1.0, 1.0, 3.0, 0.25).unwrap();
    assert!((mean_th - 1.5).abs() < 1e-15);
    assert!((var_th - 0.1875).abs() < 1e-15);

    let mut bridge_m = OnlineHigherMoments::new();

    for _ in 0..100_000 {
        let w = BrownianBridge::sample_point(0.0, 1.0, 1.0, 3.0, 0.25, &mut rng).unwrap();
        bridge_m.push(w);
    }

    assert!((bridge_m.mean().unwrap() - 1.5).abs() < 0.01);
    assert!((bridge_m.variance().unwrap() - 0.1875).abs() < 0.005);

    // Stack-backed multi-level bridge queue telescopes exactly to original target W1.
    let mut queue = BrownianBridgeQueue::<16>::new(0.0, 0.0).unwrap();
    let dw_total = queue.propose_fresh_step(1.0, &mut rng).unwrap();
    let _ = queue.refine_to(0.5, &mut rng).unwrap();
    let _ = queue.refine_to(0.25, &mut rng).unwrap();
    assert_eq!(queue.pending_depth(), 2);

    let mut sum_dw = 0.0_f64;

    while let Some(target) = queue.target() {
        sum_dw += target.value - queue.current().value;
        let _ = queue.accept_step();
    }

    assert!((queue.current().time - 1.0).abs() < 1e-15);
    assert!((sum_dw - dw_total).abs() < 1e-13);

    // 2. VossMcCartney<16> calibrated ensemble unit variance & 1/f (-1.0) empirical PSD slope.
    let mut ens_m = OnlineHigherMoments::new();

    for trial in 0..10_000_u64 {
        let mut child = rng.split(trial);
        let mut vm = VossMcCartney::<16>::new(&mut child).unwrap();

        for _ in 0..7 {
            let _ = vm.next_sample(&mut child);
        }

        ens_m.push(vm.next_sample(&mut child));
    }

    assert!(ens_m.mean().unwrap().abs() < 0.03);
    assert!(
        (ens_m.variance().unwrap() - 1.0).abs() < 0.04,
        "VossMcCartney ensemble variance = {}",
        ens_m.variance().unwrap()
    );

    let mut voss = VossMcCartney::<16>::new(&mut rng).unwrap();
    let n_psd = 65_536_usize;
    let mut pink_buf = vec![0.0_f64; n_psd];
    voss.fill_samples(&mut rng, &mut pink_buf);

    let pink_slope = welch_psd_slope(&pink_buf, 512, 4, 128);
    assert!(
        (pink_slope + 1.0).abs() < 0.18,
        "VossMcCartney PSD slope should be near -1.0, got {pink_slope}"
    );

    // 3. KasdinFilter<64> for alpha = 1.0 (1/f) and alpha = 2.0 (1/f^2).
    let mut kasdin_1 = KasdinFilter::<64>::new(1.0).unwrap();
    // Burn in filter state so transient decays before PSD measurement.
    for _ in 0..4_096 {
        let _ = kasdin_1.next_sample(&mut rng);
    }

    let mut k1_buf = vec![0.0_f64; n_psd];
    kasdin_1.fill_samples(&mut rng, &mut k1_buf);
    let k1_slope = welch_psd_slope(&k1_buf, 512, 4, 128);
    assert!(
        (k1_slope + 1.0).abs() < 0.15,
        "KasdinFilter(alpha=1.0) PSD slope should be near -1.0, got {k1_slope}"
    );

    let mut kasdin_2 = KasdinFilter::<64>::new(2.0).unwrap();
    assert!((kasdin_2.coefficients()[0] + 1.0).abs() < 1e-15);

    for &c in &kasdin_2.coefficients()[1..] {
        assert!(c.abs() < 1e-15);
    }

    let mut k2_buf = vec![0.0_f64; n_psd];
    kasdin_2.fill_samples(&mut rng, &mut k2_buf);
    let k2_slope = welch_psd_slope(&k2_buf, 512, 4, 128);
    assert!(
        (k2_slope + 2.0).abs() < 0.18,
        "KasdinFilter(alpha=2.0) PSD slope should be near -2.0, got {k2_slope}"
    );
}

// ============================================================================
// 5. Counting-Allocator Zero-Alloc Exit Gate
// ============================================================================

#[test]
fn zero_alloc_warm_loops_for_rng_ziggurat_streaming_and_stochastic() {
    let mut p64 = Philox4x64::from_seed(777);
    let mut sfc = Sfc64::new(777);
    let mut td = TDigest::new(100.0).unwrap();
    let mut moments = OnlineHigherMoments::new();
    let mut voss = VossMcCartney::<12>::new(&mut p64).unwrap();
    let mut kasdin = KasdinFilter::<32>::new(1.0).unwrap();
    let mut queue = BrownianBridgeQueue::<16>::new(0.0, 0.0).unwrap();

    let mut u_buf = [0.0_f64; 64];
    let mut n_buf = [0.0_f64; 64];
    let mut e_buf = [0.0_f64; 64];
    let mut bridge_buf = [0.0_f64; 33];

    assert_zero_allocs("Philox4x64 + Sfc64 + Ziggurat warm loop", || {
        for _ in 0..32 {
            p64.fill_uniform_f64(&mut u_buf);
            Ziggurat::fill_normal_f64(&mut p64, &mut n_buf);
            Ziggurat::fill_exponential_f64(&mut sfc, &mut e_buf);
            black_box((&u_buf, &n_buf, &e_buf));
        }
    });

    assert_zero_allocs("TDigest warm add/compress/quantile/cdf", || {
        for _ in 0..4_096 {
            let z = Ziggurat::sample_normal(&mut p64);
            td.add(z);
            moments.push(z);
        }

        let q50 = td.quantile(0.5).unwrap();
        let q99 = td.quantile(0.99).unwrap();
        let f0 = td.cdf(0.0).unwrap();
        black_box((q50, q99, f0, moments.excess_kurtosis()));
    });

    assert_zero_allocs("BrownianBridge + VossMcCartney + KasdinFilter", || {
        for _ in 0..32 {
            BrownianBridge::subdivide_dyadic_into(0.0, 0.0, 1.0, 0.5, &mut bridge_buf, &mut p64)
                .unwrap();

            let _ = queue.propose_fresh_step(1.0, &mut p64).unwrap();
            let _ = queue
                .refine_to(queue.current().time + 0.5, &mut p64)
                .unwrap();

            while queue.accept_step().is_some() {}

            let p = voss.next_sample(&mut p64);
            let k = kasdin.next_sample(&mut p64);
            black_box((&bridge_buf, p, k));
        }
    });

    // DualDirac & AllanDeviation zero-alloc verification.
    let dd_ref = DualDirac::new(-5.0, 5.0, 1.2).unwrap();
    let left_tail = [
        (-8.0, dd_ref.cdf(-8.0)),
        (-9.0, dd_ref.cdf(-9.0)),
        (-10.0, dd_ref.cdf(-10.0)),
    ];
    let right_tail = [
        (8.0, dd_ref.sf(8.0)),
        (9.0, dd_ref.sf(9.0)),
        (10.0, dd_ref.sf(10.0)),
    ];

    assert_zero_allocs("DualDirac + AllanDeviation", || {
        let fitted = DualDirac::from_tail_quantiles(&left_tail, &right_tail).unwrap();
        let tj = fitted.tj_at_ber(1e-12).unwrap();
        let odev = AllanDeviation::overlapping_from_frequency(&n_buf, 1.0, 4).unwrap();
        let mdev = AllanDeviation::modified_from_frequency(&n_buf, 1.0, 4).unwrap();
        black_box((tj, odev, mdev));
    });
}

fn linear_slope(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len() as f64;
    let mx: f64 = xs.iter().sum::<f64>() / n;
    let my: f64 = ys.iter().sum::<f64>() / n;
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;

    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        num += dx * (y - my);
        den += dx * dx;
    }

    num / den
}

/// Welch-averaged Hann-windowed periodogram log-log PSD slope over bins `[k_lo..=k_hi]`.
fn welch_psd_slope(signal: &[f64], seg_len: usize, k_lo: usize, k_hi: usize) -> f64 {
    let step = seg_len / 2;
    let mut psd = vec![0.0_f64; k_hi + 1];
    let mut segments = 0_usize;

    let mut win = Vec::with_capacity(seg_len);

    for i in 0..seg_len {
        win.push(0.5 * (1.0 - (TAU * (i as f64) / ((seg_len - 1) as f64)).cos()));
    }

    let mut start = 0_usize;

    while start + seg_len <= signal.len() {
        let seg = &signal[start..start + seg_len];
        let seg_mean = seg.iter().sum::<f64>() / (seg_len as f64);

        for (k, slot) in psd.iter_mut().enumerate().take(k_hi + 1).skip(k_lo) {
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            let omega = TAU * (k as f64) / (seg_len as f64);

            for (j, &x) in seg.iter().enumerate() {
                let xw = (x - seg_mean) * win[j];
                let (s, c) = (omega * (j as f64)).sin_cos();
                re += xw * c;
                im -= xw * s;
            }

            *slot += re * re + im * im;
        }

        segments += 1;
        start += step;
    }

    let mut log_f = Vec::with_capacity(k_hi - k_lo + 1);
    let mut log_p = Vec::with_capacity(k_hi - k_lo + 1);

    for (k, &val) in psd.iter().enumerate().take(k_hi + 1).skip(k_lo) {
        log_f.push((k as f64).ln());
        log_p.push((val / (segments as f64)).ln());
    }

    let _ = PI;
    linear_slope(&log_f, &log_p)
}

#[test]
fn streaming_reset_empty_merge_and_rng_polish() {
    const P64_CONST: Philox4x64 = Philox4x64::from_seed_and_stream(0xDEAD_BEEF, 7);
    const P32_CONST: Philox4x32 = Philox4x32::from_seed_and_stream(0x1234_5678, 9);

    macro_rules! check_forwarding {
        ($make:expr) => {{
            let mut a = $make;
            let mut b = $make;

            assert_eq!(
                a.next_f64_range(-3.0, 5.0).to_bits(),
                RngCore::next_f64_range(&mut b, -3.0, 5.0).to_bits()
            );
            assert_eq!(a.next_usize(17), RngCore::next_usize(&mut b, 17));

            let mut sa = [0, 1, 2, 3, 4, 5, 6, 7];
            let mut sb = sa;
            a.shuffle(&mut sa);
            RngCore::shuffle(&mut b, &mut sb);
            assert_eq!(sa, sb);

            assert_eq!(
                a.next_normal().to_bits(),
                RngCore::next_normal(&mut b).to_bits()
            );
            assert_eq!(
                a.next_exponential().to_bits(),
                RngCore::next_exponential(&mut b).to_bits()
            );

            let mut na = [0.0_f64; 8];
            let mut nb = [0.0_f64; 8];
            a.fill_normal_f64(&mut na);
            RngCore::fill_normal_f64(&mut b, &mut nb);
            assert_eq!(na, nb);

            let mut ea = [0.0_f64; 8];
            let mut eb = [0.0_f64; 8];
            a.fill_exponential_f64(&mut ea);
            RngCore::fill_exponential_f64(&mut b, &mut eb);
            assert_eq!(ea, eb);
        }};
    }

    // OnlineHigherMoments: negative-only push, empty merge, and reset.
    let mut m_neg = OnlineHigherMoments::new();
    m_neg.push(-10.0);
    m_neg.push(-2.0);
    assert_eq!(m_neg.min(), Some(-10.0));
    assert_eq!(m_neg.max(), Some(-2.0));

    let empty_m = OnlineHigherMoments::new();
    assert_eq!(empty_m.merge(&m_neg), m_neg);
    assert_eq!(m_neg.merge(&empty_m), m_neg);

    m_neg.reset();
    assert_eq!(m_neg.count(), 0);
    assert_eq!(m_neg.min(), None);
    assert_eq!(m_neg.max(), None);
    assert_eq!(m_neg, OnlineHigherMoments::new());

    // TDigest: positive-only merge with empty digest preserves min/max, plus reset.
    let mut td_pos = TDigest::new(100.0).unwrap();

    for i in 10..=50 {
        td_pos.add(i as f64);
    }

    let mut td_empty = TDigest::new(100.0).unwrap();
    td_pos.merge(&mut td_empty);
    assert_eq!(td_pos.min(), Some(10.0));
    assert_eq!(td_pos.max(), Some(50.0));

    let mut td_into_empty = TDigest::new(100.0).unwrap();
    td_into_empty.merge(&mut td_pos);
    assert_eq!(td_into_empty.min(), Some(10.0));
    assert_eq!(td_into_empty.max(), Some(50.0));

    td_pos.reset();
    assert_eq!(td_pos.total_weight(), 0.0);
    assert_eq!(td_pos.min(), None);
    assert_eq!(td_pos.max(), None);
    td_pos.add(-42.0);
    assert_eq!(td_pos.min(), Some(-42.0));
    assert_eq!(td_pos.max(), Some(-42.0));

    // Philox4x64 / Philox4x32: const from_seed_and_stream, word_index, advance_words.
    assert_eq!(P64_CONST.key(), [0xDEAD_BEEF, 7]);
    assert_eq!(P64_CONST.word_index(), 0);
    assert_eq!(P32_CONST.key(), [0x1234_5678, 9]);
    assert_eq!(P32_CONST.word_index(), 0);
    assert_eq!(
        Philox4x64::from_seed_and_stream(42, 0),
        Philox4x64::from_seed(42)
    );
    assert_eq!(
        Philox4x32::from_seed_and_stream(42, 0),
        Philox4x32::from_seed(42)
    );

    // Exhaustively check advance_words for Philox4x64 from every initial offset (0..4) and step (0..25).
    for init_draws in 0..5_usize {
        for step in 0..25_u64 {
            let mut ref_rng = Philox4x64::from_seed_and_stream(1234, 5678);
            let mut adv_rng = Philox4x64::from_seed_and_stream(1234, 5678);

            for _ in 0..init_draws {
                let _ = ref_rng.next_u64();
                let _ = adv_rng.next_u64();
            }

            assert_eq!(adv_rng.word_index(), init_draws % 4);

            for _ in 0..step {
                let _ = ref_rng.next_u64();
            }

            adv_rng.advance_words(step);

            assert_eq!(
                adv_rng.word_index(),
                ((init_draws as u64 + step) % 4) as usize
            );

            for _ in 0..8 {
                assert_eq!(adv_rng.next_u64(), ref_rng.next_u64());
            }
        }
    }

    // Exhaustively check advance_words for Philox4x32 from every initial offset (0..4) and step (0..25).
    for init_draws in 0..5_usize {
        for step in 0..25_u64 {
            let mut ref_rng = Philox4x32::from_seed_and_stream(1234, 5678);
            let mut adv_rng = Philox4x32::from_seed_and_stream(1234, 5678);

            for _ in 0..init_draws {
                let _ = ref_rng.next_u32();
                let _ = adv_rng.next_u32();
            }

            assert_eq!(adv_rng.word_index(), init_draws % 4);

            for _ in 0..step {
                let _ = ref_rng.next_u32();
            }

            adv_rng.advance_words(step);

            assert_eq!(
                adv_rng.word_index(),
                ((init_draws as u64 + step) % 4) as usize
            );

            for _ in 0..8 {
                assert_eq!(adv_rng.next_u32(), ref_rng.next_u32());
            }
        }
    }

    // Verify large carry propagation in advance_words on Philox4x32 & Philox4x64.
    let mut carry32 = Philox4x32::new([1, 2], [u32::MAX, 0, 0, 0]);
    carry32.advance_words(4);
    assert_eq!(carry32.counter(), [0, 1, 0, 0]);
    assert_eq!(carry32.word_index(), 0);

    let mut carry64 = Philox4x64::new([1, 2], [u64::MAX, 0, 0, 0]);
    carry64.advance_words(4);
    assert_eq!(carry64.counter(), [0, 1, 0, 0]);
    assert_eq!(carry64.word_index(), 0);

    // Inherent forwarding methods on Philox4x64, Philox4x32, Sfc64, SplitMix64 match RngCore.
    check_forwarding!(Philox4x64::from_seed(99));
    check_forwarding!(Philox4x32::from_seed(99));
    check_forwarding!(Sfc64::new(99));
    check_forwarding!(SplitMix64::new(99));
}

#[cfg(feature = "serde")]
#[test]
fn streaming_serde_json_roundtrip_empty_populated_and_zero_alloc() {
    // 1. OnlineHigherMoments: empty and populated serde_json round-trip.
    let empty_m = OnlineHigherMoments::new();
    let empty_m_json = serde_json::to_string(&empty_m).unwrap();
    let empty_m_back: OnlineHigherMoments = serde_json::from_str(&empty_m_json).unwrap();
    assert_eq!(empty_m_back, empty_m);
    assert_eq!(empty_m_back.min(), None);
    assert_eq!(empty_m_back.max(), None);

    let mut pop_m = OnlineHigherMoments::new();

    for i in -20..=30 {
        pop_m.push((i as f64) * 0.25);
    }

    let pop_m_json = serde_json::to_string(&pop_m).unwrap();
    let pop_m_back: OnlineHigherMoments = serde_json::from_str(&pop_m_json).unwrap();
    assert_eq!(pop_m_back, pop_m);

    // 2. TDigest: empty serde_json round-trip + zero-alloc warm ingestion after deserialization.
    let empty_td = TDigest::with_buffer_capacity(100.0, 128).unwrap();
    let empty_td_json = serde_json::to_string(&empty_td).unwrap();
    let mut empty_td_back: TDigest = serde_json::from_str(&empty_td_json).unwrap();
    assert_eq!(empty_td_back.total_weight(), 0.0);
    assert_eq!(empty_td_back.min(), None);
    assert_eq!(empty_td_back.max(), None);

    let mut rng = Philox4x64::from_seed(0x5EED_0001);

    assert_zero_allocs("deserialized empty TDigest warm add/quantile/cdf", || {
        for _ in 0..2_048 {
            empty_td_back.add(rng.next_normal());
        }

        let q50 = empty_td_back.quantile(0.5).unwrap();
        let q95 = empty_td_back.quantile(0.95).unwrap();
        let cdf0 = empty_td_back.cdf(0.0).unwrap();
        black_box((q50, q95, cdf0));
    });

    assert_eq!(empty_td_back.total_weight(), 2_048.0);
    assert!(empty_td_back.quantile(0.5).unwrap().abs() < 0.15);

    // 3. TDigest: populated serde_json round-trip + exact quantile parity + zero-alloc warm loop.
    let mut pop_td = TDigest::new(100.0).unwrap();

    for _ in 0..1_000 {
        pop_td.add(rng.next_normal());
    }

    let q50_before = pop_td.quantile(0.5).unwrap();
    let q99_before = pop_td.quantile(0.99).unwrap();

    let pop_td_json = serde_json::to_string(&pop_td).unwrap();
    let mut pop_td_back: TDigest = serde_json::from_str(&pop_td_json).unwrap();

    assert_eq!(pop_td_back.total_weight(), pop_td.total_weight());
    assert_eq!(pop_td_back.min(), pop_td.min());
    assert_eq!(pop_td_back.max(), pop_td.max());
    assert_eq!(pop_td_back.quantile(0.5).unwrap(), q50_before);
    assert_eq!(pop_td_back.quantile(0.99).unwrap(), q99_before);

    assert_zero_allocs("deserialized populated TDigest warm add/quantile", || {
        for _ in 0..2_048 {
            pop_td_back.add(rng.next_normal());
        }

        let q = pop_td_back.quantile(0.9).unwrap();
        black_box(q);
    });
}

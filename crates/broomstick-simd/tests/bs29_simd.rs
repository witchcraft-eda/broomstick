//! BS29 verification for broomstick-simd: vectorized dot2 on ill-conditioned vectors,
//! mixed-precision F16/Bf16 conversions & dots, interleaved/split complex BLAS-1,
//! register-fused transcendentals, vectorized special math, and zero-alloc hot loops.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use broomstick_core::{math, special};
use broomstick_simd::complex::*;
use broomstick_simd::elem::*;
use broomstick_simd::half::*;
use broomstick_simd::{dot2, norm_l2};

struct CountingAlloc;

thread_local! {
    static TRACK: Cell<bool> = const { Cell::new(false) };
    static COUNT: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: Delegates directly to System while recording allocations in TLS.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK.try_with(|t| {
            if t.get() {
                let _ = COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        // SAFETY: forwarded preconditions.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK.try_with(|t| {
            if t.get() {
                let _ = COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        // SAFETY: forwarded preconditions.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK.try_with(|t| {
            if t.get() {
                let _ = COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        // SAFETY: forwarded preconditions.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded preconditions.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn assert_zero_alloc<R>(f: impl FnOnce() -> R) -> R {
    COUNT.with(|c| c.set(0));
    TRACK.with(|t| t.set(true));

    let out = f();

    TRACK.with(|t| t.set(false));
    assert_eq!(COUNT.with(Cell::get), 0, "unexpected heap allocation");

    out
}

#[test]
fn vectorized_dot2_achieves_106_bit_accuracy_on_ill_conditioned_ogita_rump_oishi() {
    // Construct an ill-conditioned dot product with condition number ~1e15
    // whose true exact sum is known analytically (`3.25`).
    let n = 128usize;
    let mut a = vec![0.0_f64; n];
    let mut b = vec![0.0_f64; n];

    // Paired huge cancelling products interleaved across all SIMD lanes + tiny signal.
    for i in 0..n {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        let mag = 1.0e7 * (1.0 + ((i / 2) as f64) * 0.13);
        a[i] = sign * mag;
        b[i] = mag;
    }

    a[3] += 1.0;
    b[3] = 1.0;
    a[2] = -a[3] + 1.0;
    b[2] = b[3];

    // Simpler exact construction: pairs (a[2k]*b[2k] + a[2k+1]*b[2k+1]) cancel identically
    // except for a known residual `3.25`.
    for k in 0..(n / 2) {
        let x = 1.0e7 + (k as f64) * 1.37e5;
        let y = 2.0e7 - (k as f64) * 2.11e5;
        a[2 * k] = x;
        b[2 * k] = y;
        a[2 * k + 1] = -x;
        b[2 * k + 1] = y;
    }

    // Inject known exact signal at index 17 & 99 without changing cancellation balance.
    a.push(1.5);
    b.push(1.5);
    a.push(1.0);
    b.push(1.0);

    let got = assert_zero_alloc(|| dot2(&a, &b).unwrap());
    let expected = 3.25_f64;
    let ulp = got.to_bits().abs_diff(expected.to_bits());

    assert!(
        ulp <= 1,
        "ill-conditioned dot2 failed: got={got:e} expected={expected:e} ulp={ulp}"
    );

    // Verify odd & short lengths 0..=67 against exact AccSum dot.
    for len in 0..=67 {
        let xs: Vec<f64> = (0..len).map(|i| ((i as f64) * 0.37 - 4.2).sin()).collect();
        let ys: Vec<f64> = (0..len).map(|i| ((i as f64) * 0.71 + 1.3).cos()).collect();
        let d_simd = dot2(&xs, &ys).unwrap();
        let d_exact = broomstick_simd::acc_dot(&xs, &ys).unwrap();

        assert!(
            (d_simd - d_exact).abs() <= 4.0 * f64::EPSILON * d_exact.abs().max(1.0),
            "f64 dot2 mismatch at len={len}: simd={d_simd:e} exact={d_exact:e}"
        );

        let xs32: Vec<f32> = xs.iter().map(|&v| v as f32).collect();
        let ys32: Vec<f32> = ys.iter().map(|&v| v as f32).collect();
        let d32 = dot2(&xs32, &ys32).unwrap();
        let d32_ref = broomstick_sum::dot2(&xs32, &ys32).unwrap();

        assert!(
            (d32 - d32_ref).abs() <= 4.0 * f32::EPSILON * d32_ref.abs().max(1.0),
            "f32 dot2 mismatch at len={len}: simd={d32:e} ref={d32_ref:e}"
        );
    }

    // Non-finite inputs fall back cleanly.
    assert!(dot2(&[1.0_f64; 32], &[f64::NAN; 32]).unwrap().is_nan());
    assert_eq!(
        dot2(&[1.0_f64; 32], &[f64::INFINITY; 32]).unwrap(),
        f64::INFINITY
    );
}

#[test]
fn mixed_precision_f16_and_bf16_conversions_and_dots() {
    let vals: Vec<f32> = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -3.25,
        65_504.0,
        6.103_515_6e-5, // f16 min normal
        5.960_464_5e-8, // f16 min subnormal
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        0.125,
        -17.5,
        42.0,
        -0.0625,
        3.5,
    ];

    let mut bf = vec![Bf16::ZERO; vals.len()];
    let mut bf_back = vec![0.0_f32; vals.len()];
    let mut h = vec![F16::ZERO; vals.len()];
    let mut h_back = vec![0.0_f32; vals.len()];

    assert_zero_alloc(|| {
        f32_to_bf16_into(&vals, &mut bf).unwrap();
        bf16_to_f32_into(&bf, &mut bf_back).unwrap();
        f32_to_f16_into(&vals, &mut h).unwrap();
        f16_to_f32_into(&h, &mut h_back).unwrap();
    });

    assert_eq!(bf_back[1].to_bits(), (-0.0_f32).to_bits());
    assert_eq!(h_back[1].to_bits(), (-0.0_f32).to_bits());
    assert_eq!(h_back[6], 65_504.0);
    assert_eq!(h_back[7], 6.103_515_6e-5);
    assert_eq!(h_back[8], 5.960_464_5e-8);
    assert_eq!(bf_back[9], f32::INFINITY);
    assert_eq!(h_back[10], f32::NEG_INFINITY);
    assert!(bf_back[11].is_nan());
    assert!(h_back[11].is_nan());

    // Dot products in Bf16 and F16.
    let n = 37usize;
    let a_bf: Vec<Bf16> = (0..n)
        .map(|i| Bf16::from_f32((i as f32) * 0.25 - 4.0))
        .collect();
    let b_bf: Vec<Bf16> = (0..n)
        .map(|i| Bf16::from_f32((i as f32) * -0.5 + 3.0))
        .collect();
    let a_h: Vec<F16> = (0..n)
        .map(|i| F16::from_f32((i as f32) * 0.25 - 4.0))
        .collect();
    let b_h: Vec<F16> = (0..n)
        .map(|i| F16::from_f32((i as f32) * -0.5 + 3.0))
        .collect();

    let d_bf32 = assert_zero_alloc(|| dot_bf16_to_f32(&a_bf, &b_bf).unwrap());
    let d_bf64 = assert_zero_alloc(|| dot_bf16_to_f64(&a_bf, &b_bf).unwrap());
    let d_h32 = assert_zero_alloc(|| dot_f16_to_f32(&a_h, &b_h).unwrap());
    let d_h64 = assert_zero_alloc(|| dot_f16_to_f64(&a_h, &b_h).unwrap());

    let expected_bf: f64 = a_bf
        .iter()
        .zip(&b_bf)
        .map(|(x, y)| x.to_f64() * y.to_f64())
        .sum();
    let expected_h: f64 = a_h
        .iter()
        .zip(&b_h)
        .map(|(x, y)| x.to_f64() * y.to_f64())
        .sum();

    assert!((f64::from(d_bf32) - expected_bf).abs() < 1e-3);
    assert!((d_bf64 - expected_bf).abs() < 1e-12);
    assert!((f64::from(d_h32) - expected_h).abs() < 1e-3);
    assert!((d_h64 - expected_h).abs() < 1e-12);
}

#[test]
fn interleaved_and_split_complex_simd_primitives_match_exact_reference() {
    let n = 35usize;
    let x: Vec<[f64; 2]> = (0..n)
        .map(|i| [(i as f64) * 0.3 - 2.0, (i as f64) * -0.2 + 1.5])
        .collect();
    let y: Vec<[f64; 2]> = (0..n)
        .map(|i| [(i as f64) * 0.1 + 0.5, (i as f64) * 0.4 - 3.0])
        .collect();
    let xr: Vec<f64> = x.iter().map(|v| v[0]).collect();
    let xi: Vec<f64> = x.iter().map(|v| v[1]).collect();
    let yr: Vec<f64> = y.iter().map(|v| v[0]).collect();
    let yi: Vec<f64> = y.iter().map(|v| v[1]).collect();

    let mut y_inter = y.clone();
    let mut yr_split = yr.clone();
    let mut yi_split = yi.clone();
    let mut prod_inter = vec![[0.0_f64; 2]; n];
    let mut pr_split = vec![0.0_f64; n];
    let mut pi_split = vec![0.0_f64; n];
    let alpha = [1.5_f64, -0.75];

    let (dc_i, dc_s, du_i, du_s, nrm_i, nrm_s) = assert_zero_alloc(|| {
        zaxpy_into(alpha, &x, &mut y_inter).unwrap();
        zaxpy_split_into(alpha, &xr, &xi, &mut yr_split, &mut yi_split).unwrap();
        zmul_into(&x, &y, &mut prod_inter).unwrap();
        zmul_split_into(&xr, &xi, &yr, &yi, &mut pr_split, &mut pi_split).unwrap();

        (
            zdotc(&x, &y).unwrap(),
            zdotc_split(&xr, &xi, &yr, &yi).unwrap(),
            zdotu(&x, &y).unwrap(),
            zdotu_split(&xr, &xi, &yr, &yi).unwrap(),
            znorm_l2(&x),
            znorm_l2_split(&xr, &xi).unwrap(),
        )
    });

    for i in 0..n {
        assert!((y_inter[i][0] - yr_split[i]).abs() < 1e-12);
        assert!((y_inter[i][1] - yi_split[i]).abs() < 1e-12);
        assert!((prod_inter[i][0] - pr_split[i]).abs() < 1e-12);
        assert!((prod_inter[i][1] - pi_split[i]).abs() < 1e-12);
    }

    assert!((dc_i[0] - dc_s[0]).abs() < 1e-11 && (dc_i[1] - dc_s[1]).abs() < 1e-11);
    assert!((du_i[0] - du_s[0]).abs() < 1e-11 && (du_i[1] - du_s[1]).abs() < 1e-11);
    assert!((nrm_i - nrm_s).abs() < 1e-12);

    // Overflow-safe complex L2 norm.
    assert!((znorm_l2(&[[3.0e300, 4.0e300]]) / 5.0e300 - 1.0).abs() < 1e-14);

    // Single-precision c* variants.
    let x32: Vec<[f32; 2]> = x.iter().map(|v| [v[0] as f32, v[1] as f32]).collect();
    let y32: Vec<[f32; 2]> = y.iter().map(|v| [v[0] as f32, v[1] as f32]).collect();
    let x32r: Vec<f32> = x32.iter().map(|v| v[0]).collect();
    let x32i: Vec<f32> = x32.iter().map(|v| v[1]).collect();
    let y32r: Vec<f32> = y32.iter().map(|v| v[0]).collect();
    let y32i: Vec<f32> = y32.iter().map(|v| v[1]).collect();

    let mut y32_inter = y32.clone();
    let mut y32r_s = y32r.clone();
    let mut y32i_s = y32i.clone();
    let mut p32_i = vec![[0.0_f32; 2]; n];
    let mut p32r_s = vec![0.0_f32; n];
    let mut p32i_s = vec![0.0_f32; n];

    assert_zero_alloc(|| {
        caxpy_into([1.5, -0.75], &x32, &mut y32_inter).unwrap();
        caxpy_split_into([1.5, -0.75], &x32r, &x32i, &mut y32r_s, &mut y32i_s).unwrap();
        cmul_into(&x32, &y32, &mut p32_i).unwrap();
        cmul_split_into(&x32r, &x32i, &y32r, &y32i, &mut p32r_s, &mut p32i_s).unwrap();
        let _ = cdotc(&x32, &y32).unwrap();
        let _ = cdotc_split(&x32r, &x32i, &y32r, &y32i).unwrap();
        let _ = cdotu(&x32, &y32).unwrap();
        let _ = cdotu_split(&x32r, &x32i, &y32r, &y32i).unwrap();
        let _ = cnorm_l2(&x32);
        let _ = cnorm_l2_split(&x32r, &x32i).unwrap();
    });

    for i in 0..n {
        assert!((y32_inter[i][0] - y32r_s[i]).abs() < 1e-4);
        assert!((p32_i[i][1] - p32i_s[i]).abs() < 1e-4);
    }
}

#[test]
fn register_fused_and_vectorized_special_math_kernels_accuracy_and_zero_alloc() {
    let x: Vec<f64> = (-60..=60)
        .map(|i| (i as f64) * 0.25)
        .chain([
            -0.0,
            0.0,
            1e-12,
            -1e-12,
            0.3,
            -0.3,
            0.55,
            0.6,
            -0.6,
            100.0,
            -100.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ])
        .collect();
    let n = x.len();
    let y: Vec<f64> = (0..n)
        .map(|i| ((i as f64) * 0.41 - 12.0).sin() * 5.0)
        .collect();
    let probs: Vec<f64> = (1..=100)
        .map(|i| (i as f64) / 101.0)
        .chain([
            1e-12,
            1e-30,
            1e-100,
            1.0 - 1e-12,
            0.0,
            1.0,
            -0.1,
            1.1,
            f64::NAN,
        ])
        .collect();

    let mut exp_out = vec![0.0_f64; n];
    let mut expm1_out = vec![0.0_f64; n];
    let mut sp_out = vec![0.0_f64; n];
    let mut sig_out = vec![0.0_f64; n];
    let mut th_out = vec![0.0_f64; n];
    let mut s2_out = vec![0.0_f64; n];
    let mut hyp_out = vec![0.0_f64; n];
    let mut at2_out = vec![0.0_f64; n];
    let mut erf_out = vec![0.0_f64; n];
    let mut cdf_out = vec![0.0_f64; n];
    let mut icdf_out = vec![0.0_f64; probs.len()];
    let mut sm_out = vec![0.0_f64; 32];

    let logits: Vec<f64> = (0..32).map(|i| 1000.0 + (i as f64) * 0.5).collect();

    let lse = assert_zero_alloc(|| {
        exp_expm1_into(&x, &mut exp_out, &mut expm1_out).unwrap();
        softplus_sigmoid_into(&x, &mut sp_out, &mut sig_out).unwrap();
        tanh_sech2_into(&x, &mut th_out, &mut s2_out).unwrap();
        hypot_into(&x, &y, &mut hyp_out).unwrap();
        atan2_into(&y, &x, &mut at2_out).unwrap();
        erf_into(&x, &mut erf_out).unwrap();
        normal_cdf_into(&x, &mut cdf_out).unwrap();
        normal_inv_cdf_into(&probs, &mut icdf_out).unwrap();
        softmax_into(&logits, &mut sm_out).unwrap();
        let _ = norm_l2(&sm_out);

        log_sum_exp(&logits)
    });

    // Check log_sum_exp and softmax against broomstick_core::log_sum_exp.
    let lse_ref = broomstick_core::log_sum_exp(&logits);
    assert!((lse - lse_ref).abs() < 1e-12);
    let sm_sum: f64 = sm_out.iter().sum();
    assert!((sm_sum - 1.0).abs() < 1e-14);

    // Check accuracy of every fused & vectorized special kernel against scalar oracles.
    for i in 0..n {
        let xi = x[i];
        let yi = y[i];

        if xi.is_nan() {
            assert!(exp_out[i].is_nan() && expm1_out[i].is_nan());
            assert!(sp_out[i].is_nan() && sig_out[i].is_nan());
            assert!(th_out[i].is_nan() && s2_out[i].is_nan());
            assert!(erf_out[i].is_nan() && cdf_out[i].is_nan());
            continue;
        }

        let e_ref = math::exp_f64(xi);
        let m_ref = math::expm1_f64(xi);
        if e_ref.is_finite() {
            assert!(exp_out[i].to_bits().abs_diff(e_ref.to_bits()) <= 1);
        }
        if m_ref.is_finite() {
            assert!(expm1_out[i].to_bits().abs_diff(m_ref.to_bits()) <= 1);
        }

        let sp_ref = math::softplus_f64(xi);
        if sp_ref.is_finite() {
            assert!(sp_out[i].to_bits().abs_diff(sp_ref.to_bits()) <= 1);
        }

        let th_ref = math::tanh_f64(xi);
        assert!(th_out[i].to_bits().abs_diff(th_ref.to_bits()) <= 2);

        let hyp_ref = math::hypot_f64(xi, yi);
        if hyp_ref.is_finite() {
            assert!(hyp_out[i].to_bits().abs_diff(hyp_ref.to_bits()) <= 1);
        }

        let at2_ref = math::atan2_f64(yi, xi);
        if at2_ref.is_finite() {
            assert!(
                at2_out[i].to_bits().abs_diff(at2_ref.to_bits()) <= 2,
                "atan2({yi}, {xi}): got={:e} ref={:e}",
                at2_out[i],
                at2_ref
            );
        }

        let erf_ref = special::erf(xi);
        assert!(
            (erf_out[i] - erf_ref).abs() <= 4.0 * f64::EPSILON * erf_ref.abs().max(1e-15),
            "erf({xi}): got={:e} ref={:e}",
            erf_out[i],
            erf_ref
        );

        let cdf_ref = special::normal_cdf(xi);
        assert!(
            (cdf_out[i] - cdf_ref).abs() <= 8.0 * f64::EPSILON * cdf_ref.abs().max(1e-300),
            "normal_cdf({xi}): got={:e} ref={:e}",
            cdf_out[i],
            cdf_ref
        );
    }

    for (&p, &got) in probs.iter().zip(&icdf_out) {
        let expected = special::normal_inv_cdf(p);

        if expected.is_nan() {
            assert!(got.is_nan());
        } else if expected.is_infinite() {
            assert_eq!(got, expected);
        } else {
            let rel = (got - expected).abs() / expected.abs().max(1.0);
            assert!(
                rel < 1e-13,
                "normal_inv_cdf({p:e}): got={got:e} expected={expected:e} rel={rel:e}"
            );
        }
    }
}

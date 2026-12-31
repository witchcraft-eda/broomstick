//! BS35 verification for `broomstick-simd`:
//! - `<= 1 ULP` accuracy across finite domains + IEEE edge cases for `F64x2/4/8` and `F32x4/8/16`,
//! - 1M-vector SHA-256 bit-identical parity between portable scalar/lane paths, hardware SIMD,
//!   runtime `dispatch_simd_f64`/`dispatch_simd_f32`, and `broomstick-simd::elem`,
//! - `argmin`/`argmax`, `classify_counts`, `block_min_max_into`, `bucket_min_max_into`, `nt_copy`
//!   parity vs scalar reference, edge cases, and release throughput (`>= 3 GB/s`),
//! - counting-allocator `alloc_count == 0` on warm lane & scan loops.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Instant;

use broomstick_core::DoubleDouble;
use broomstick_simd::elem;
use broomstick_simd::lanes::portable::{
    PortableF32x4, PortableF32x8, PortableF32x16, PortableF64x2, PortableF64x4, PortableF64x8,
};
use broomstick_simd::lanes::{
    BranchlessMask, BranchlessReal, F32x4, F32x8, F32x16, F64x2, F64x4, F64x8, FixedWidthSimd,
    Mask32x4, Mask64x2, SimdKernel, SimdVector, active_backend, dispatch_simd_f32,
    dispatch_simd_f64,
};
use broomstick_simd::scan::portable as scan_portable;
use broomstick_simd::scan::{
    BlockMinMax, ClassifyCounts, argmax, argmin, argmin_argmax, block_min_max_into,
    bucket_min_max_into, classify_counts, is_strictly_increasing, nt_copy,
};
use broomstick_simd::{LengthMismatch, axpby_into, axpy_out_into, scale_assign_into, scale_into};

struct CountingAlloc;

thread_local! {
    static TRACK: Cell<bool> = const { Cell::new(false) };
    static COUNT: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: Delegates directly to `System` while counting allocations in thread-local storage.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK.try_with(|t| {
            if t.get() {
                let _ = COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });

        // SAFETY: Forwarded preconditions.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK.try_with(|t| {
            if t.get() {
                let _ = COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });

        // SAFETY: Forwarded preconditions.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK.try_with(|t| {
            if t.get() {
                let _ = COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });

        // SAFETY: Forwarded preconditions.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarded preconditions.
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

/// Minimal FIPS 180-4 SHA-256 for bit-exact vector parity verification.
struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    fn new() -> Self {
        Self {
            state: [
                0x6a09_e667,
                0xbb67_ae85,
                0x3c6e_f372,
                0xa54f_f53a,
                0x510e_527f,
                0x9b05_688c,
                0x1f83_d9ab,
                0x5be0_cd19,
            ],
            buf: [0; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0_u32; 64];

        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }

        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;

        for (&k_i, &w_i) in Self::K.iter().zip(&w) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k_i)
                .wrapping_add(w_i);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }

        for (slot, delta) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *slot = slot.wrapping_add(delta);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);

        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];

            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }

        let (chunks, rem) = data.as_chunks::<64>();

        for block in chunks {
            self.compress(block);
        }

        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    fn update_f64_slice(&mut self, xs: &[f64]) {
        for &x in xs {
            self.update(&x.to_le_bytes());
        }
    }

    fn update_f32_slice(&mut self, xs: &[f32]) {
        for &x in xs {
            self.update(&x.to_le_bytes());
        }
    }

    fn finalize_hex(mut self) -> String {
        let bits = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }

        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bits.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut hex = String::with_capacity(64);

        for word in self.state {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{word:08x}");
        }

        hex
    }
}

fn ulp_diff_f64(a: f64, b: f64) -> u64 {
    if a.is_nan() && b.is_nan() {
        return 0;
    }

    if a.is_nan() || b.is_nan() {
        return u64::MAX;
    }

    if a == b {
        return 0;
    }

    if a.is_infinite() || b.is_infinite() {
        return if a == b { 0 } else { u64::MAX };
    }

    let ai = a.to_bits() as i64;
    let bi = b.to_bits() as i64;
    let ao = if ai < 0 { i64::MIN - ai } else { ai };
    let bo = if bi < 0 { i64::MIN - bi } else { bi };

    ao.abs_diff(bo)
}

fn ulp_diff_f32(a: f32, b: f32) -> u32 {
    if a.is_nan() && b.is_nan() {
        return 0;
    }

    if a.is_nan() || b.is_nan() {
        return u32::MAX;
    }

    if a == b {
        return 0;
    }

    if a.is_infinite() || b.is_infinite() {
        return if a == b { 0 } else { u32::MAX };
    }

    let ai = a.to_bits() as i32;
    let bi = b.to_bits() as i32;
    let ao = if ai < 0 { i32::MIN - ai } else { ai };
    let bo = if bi < 0 { i32::MIN - bi } else { bi };

    ao.abs_diff(bo)
}

fn assert_bits_or_nan_f64(a: f64, b: f64, ctx: &str) {
    assert_eq!(
        a.is_nan(),
        b.is_nan(),
        "{ctx}: nan mismatch ({a:?} vs {b:?})"
    );

    if !a.is_nan() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{ctx}: bit mismatch ({a:e} [{:#018x}] vs {b:e} [{:#018x}])",
            a.to_bits(),
            b.to_bits()
        );
    }
}

fn assert_bits_or_nan_f32(a: f32, b: f32, ctx: &str) {
    assert_eq!(
        a.is_nan(),
        b.is_nan(),
        "{ctx}: nan mismatch ({a:?} vs {b:?})"
    );

    if !a.is_nan() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{ctx}: bit mismatch ({a:e} [{:#010x}] vs {b:e} [{:#010x}])",
            a.to_bits(),
            b.to_bits()
        );
    }
}

#[test]
fn lane_elementary_ulp_accuracy_and_ieee_edge_cases() {
    // 1) Dense finite + edge domain for f64 across F64x2, F64x4, F64x8.
    let mut xs64: Vec<f64> = vec![
        0.0,
        -0.0,
        f64::from_bits(1),
        -f64::from_bits(1),
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        1.0e-16,
        -1.0e-16,
        1.0e-8,
        -1.0e-8,
        0.25,
        -0.25,
        0.29,
        -0.29,
        0.55,
        -0.55,
        0.6,
        -0.6,
        1.0,
        -1.0,
        2.5,
        -2.5,
        19.9,
        -19.9,
        20.0,
        -20.0,
        40.0,
        -40.0,
        100.0,
        -100.0,
        708.0,
        -708.0,
        709.5,
        -740.0,
        1000.0,
        -1000.0,
        1.0e6,
        -1.0e6,
        1.0e150,
        -1.0e150,
        f64::MAX,
        f64::MIN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];

    for i in -400..=400 {
        xs64.push((i as f64) * 0.037_123_456);
    }

    for i in 1..=200 {
        xs64.push(((i as f64) * 0.13).exp());
    }

    let n64 = xs64.len();
    let mut out_v2 = vec![0.0_f64; n64];
    let mut out_v4 = vec![0.0_f64; n64];
    let mut out_v8 = vec![0.0_f64; n64];

    macro_rules! check_f64_unary {
        ($name:expr, $op:expr, $dd_oracle:expr) => {{
            F64x2::for_each_chunk(&xs64, &mut out_v2, $op).unwrap();
            F64x4::for_each_chunk(&xs64, &mut out_v4, $op).unwrap();
            F64x8::for_each_chunk(&xs64, &mut out_v8, $op).unwrap();

            for (i, &x) in xs64.iter().enumerate() {
                let s = $op(x);

                assert_bits_or_nan_f64(out_v2[i], s, concat!($name, " F64x2 vs scalar"));
                assert_bits_or_nan_f64(out_v4[i], s, concat!($name, " F64x4 vs scalar"));
                assert_bits_or_nan_f64(out_v8[i], s, concat!($name, " F64x8 vs scalar"));

                if x.is_finite() {
                    let oracle: DoubleDouble = $dd_oracle(DoubleDouble::from(x));
                    let expected = oracle.rounded();

                    if expected.is_finite() && expected.abs() >= f64::MIN_POSITIVE {
                        let ulp = ulp_diff_f64(s, expected);
                        assert!(
                            ulp <= 1,
                            "{} f64 exceeded 1 ULP: ulp={ulp} at x={x:e} (got={s:e}, oracle={expected:e})",
                            $name
                        );
                    }
                }
            }
        }};
    }

    check_f64_unary!("sqrt", BranchlessReal::sqrt, BranchlessReal::sqrt);
    check_f64_unary!("exp", BranchlessReal::exp, BranchlessReal::exp);
    check_f64_unary!("exp_m1", BranchlessReal::exp_m1, BranchlessReal::exp_m1);
    check_f64_unary!("exp_expm1.0", |v| BranchlessReal::exp_expm1(v).0, |v| {
        BranchlessReal::exp_expm1(v).0
    });
    check_f64_unary!("exp_expm1.1", |v| BranchlessReal::exp_expm1(v).1, |v| {
        BranchlessReal::exp_expm1(v).1
    });
    check_f64_unary!("ln", BranchlessReal::ln, BranchlessReal::ln);
    check_f64_unary!("ln_1p", BranchlessReal::ln_1p, BranchlessReal::ln_1p);
    check_f64_unary!("tanh", BranchlessReal::tanh, BranchlessReal::tanh);
    check_f64_unary!("tanh_sech2.0", |v| BranchlessReal::tanh_sech2(v).0, |v| {
        BranchlessReal::tanh_sech2(v).0
    });
    check_f64_unary!("tanh_sech2.1", |v| BranchlessReal::tanh_sech2(v).1, |v| {
        BranchlessReal::tanh_sech2(v).1
    });
    check_f64_unary!("sin", BranchlessReal::sin, BranchlessReal::sin);
    check_f64_unary!("cos", BranchlessReal::cos, BranchlessReal::cos);
    check_f64_unary!(
        "softplus",
        BranchlessReal::softplus,
        BranchlessReal::softplus
    );
    check_f64_unary!("sigmoid", BranchlessReal::sigmoid, BranchlessReal::sigmoid);
    check_f64_unary!("limexp", |v| BranchlessReal::limexp(v, 35.0), |v| {
        BranchlessReal::limexp(v, 35.0)
    });
    check_f64_unary!(
        "limexp_deriv",
        |v| BranchlessReal::limexp_with_deriv(v, 35.0).1,
        |v| BranchlessReal::limexp_with_deriv(v, 35.0).1
    );
    check_f64_unary!(
        "va_limexp",
        |v| BranchlessReal::va_limexp_with_deriv(v, 35.0).0,
        |v| BranchlessReal::va_limexp_with_deriv(v, 35.0).0
    );
    check_f64_unary!(
        "va_limexp_deriv",
        |v| BranchlessReal::va_limexp_with_deriv(v, 35.0).1,
        |v| BranchlessReal::va_limexp_with_deriv(v, 35.0).1
    );
    check_f64_unary!(
        "smooth_abs",
        |v| BranchlessReal::smooth_abs(v, 1.0e-3),
        |v| BranchlessReal::smooth_abs(v, 1.0e-3)
    );
    check_f64_unary!(
        "smooth_abs_vec",
        |v| BranchlessReal::smooth_abs_vec(v, BranchlessReal::constant_like(v, 1.0e-3)),
        |v| BranchlessReal::smooth_abs_vec(v, BranchlessReal::constant_like(v, 1.0e-3))
    );
    check_f64_unary!(
        "smooth_max",
        |v| BranchlessReal::smooth_max(v, BranchlessReal::constant_like(v, 0.25), 1.0e-3),
        |v| BranchlessReal::smooth_max(v, BranchlessReal::constant_like(v, 0.25), 1.0e-3)
    );
    check_f64_unary!(
        "smooth_max_vec",
        |v| BranchlessReal::smooth_max_vec(
            v,
            BranchlessReal::constant_like(v, 0.25),
            BranchlessReal::constant_like(v, 1.0e-3)
        ),
        |v| BranchlessReal::smooth_max_vec(
            v,
            BranchlessReal::constant_like(v, 0.25),
            BranchlessReal::constant_like(v, 1.0e-3)
        )
    );
    check_f64_unary!(
        "smooth_min",
        |v| BranchlessReal::smooth_min(v, BranchlessReal::constant_like(v, -0.25), 1.0e-3),
        |v| BranchlessReal::smooth_min(v, BranchlessReal::constant_like(v, -0.25), 1.0e-3)
    );
    check_f64_unary!(
        "smooth_min_vec",
        |v| BranchlessReal::smooth_min_vec(
            v,
            BranchlessReal::constant_like(v, -0.25),
            BranchlessReal::constant_like(v, 1.0e-3)
        ),
        |v| BranchlessReal::smooth_min_vec(
            v,
            BranchlessReal::constant_like(v, -0.25),
            BranchlessReal::constant_like(v, 1.0e-3)
        )
    );
    check_f64_unary!(
        "smooth_clamp",
        |v| BranchlessReal::smooth_clamp(
            v,
            BranchlessReal::constant_like(v, 0.5),
            BranchlessReal::constant_like(v, 2.5),
            1.0e-3
        ),
        |v| BranchlessReal::smooth_clamp(
            v,
            BranchlessReal::constant_like(v, 0.5),
            BranchlessReal::constant_like(v, 2.5),
            1.0e-3
        )
    );
    check_f64_unary!(
        "smooth_clamp_vec",
        |v| BranchlessReal::smooth_clamp_vec(
            v,
            BranchlessReal::constant_like(v, 0.5),
            BranchlessReal::constant_like(v, 2.5),
            BranchlessReal::constant_like(v, 1.0e-3)
        ),
        |v| BranchlessReal::smooth_clamp_vec(
            v,
            BranchlessReal::constant_like(v, 0.5),
            BranchlessReal::constant_like(v, 2.5),
            BranchlessReal::constant_like(v, 1.0e-3)
        )
    );

    // Also verify asymmetric zero-crossing smooth_clamp([-1.5, 2.5]) is bit-identical across
    // all lane widths and matches DoubleDouble within 1 ULP away from its zero crossing
    // (and within 2 ULP of the intermediate offset scale across the zero crossing).
    F64x2::for_each_chunk(&xs64, &mut out_v2, |v| {
        v.smooth_clamp(v.constant_like(-1.5), v.constant_like(2.5), 1.0e-3)
    })
    .unwrap();
    F64x4::for_each_chunk(&xs64, &mut out_v4, |v| {
        v.smooth_clamp(v.constant_like(-1.5), v.constant_like(2.5), 1.0e-3)
    })
    .unwrap();
    F64x8::for_each_chunk(&xs64, &mut out_v8, |v| {
        v.smooth_clamp(v.constant_like(-1.5), v.constant_like(2.5), 1.0e-3)
    })
    .unwrap();

    for (i, &x) in xs64.iter().enumerate() {
        let s = x.smooth_clamp(-1.5, 2.5, 1.0e-3);

        assert_bits_or_nan_f64(out_v2[i], s, "smooth_clamp_asym F64x2 vs scalar");
        assert_bits_or_nan_f64(out_v4[i], s, "smooth_clamp_asym F64x4 vs scalar");
        assert_bits_or_nan_f64(out_v8[i], s, "smooth_clamp_asym F64x8 vs scalar");

        if x.is_finite() {
            let expected = DoubleDouble::from(x)
                .smooth_clamp(DoubleDouble::from(-1.5), DoubleDouble::from(2.5), 1.0e-3)
                .rounded();

            if expected.is_finite() && expected.abs() >= 1.0e-6 {
                assert!(
                    ulp_diff_f64(s, expected) <= 1,
                    "smooth_clamp_asym f64 ulp={} at x={x:e}: got={s:e} oracle={expected:e}",
                    ulp_diff_f64(s, expected)
                );
            } else if expected.is_finite() {
                assert!(
                    (s - expected).abs() <= 1.0e-22,
                    "smooth_clamp_asym f64 zero-crossing err={} at x={x:e}",
                    (s - expected).abs()
                );
            }
        }
    }

    // 2) Dense finite + edge domain for f32 across F32x4, F32x8, F32x16.
    let mut xs32: Vec<f32> = vec![
        0.0,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1.0e-6,
        -1.0e-6,
        0.25,
        -0.25,
        0.55,
        -0.55,
        0.6,
        -0.6,
        1.0,
        -1.0,
        9.9,
        -9.9,
        10.0,
        -10.0,
        35.0,
        -35.0,
        87.0,
        -87.0,
        90.0,
        -100.0,
        1.0e5,
        -1.0e5,
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];

    for i in -400..=400 {
        xs32.push((i as f32) * 0.041_37);
    }

    let n32 = xs32.len();
    let mut o32_4 = vec![0.0_f32; n32];
    let mut o32_8 = vec![0.0_f32; n32];
    let mut o32_16 = vec![0.0_f32; n32];

    macro_rules! check_f32_unary {
        ($name:expr, $op:expr, $f64_oracle:expr) => {{
            F32x4::for_each_chunk(&xs32, &mut o32_4, $op).unwrap();
            F32x8::for_each_chunk(&xs32, &mut o32_8, $op).unwrap();
            F32x16::for_each_chunk(&xs32, &mut o32_16, $op).unwrap();

            for (i, &x) in xs32.iter().enumerate() {
                let s = $op(x);

                assert_bits_or_nan_f32(o32_4[i], s, concat!($name, " F32x4 vs scalar"));
                assert_bits_or_nan_f32(o32_8[i], s, concat!($name, " F32x8 vs scalar"));
                assert_bits_or_nan_f32(o32_16[i], s, concat!($name, " F32x16 vs scalar"));

                if x.is_finite() {
                    let expected = $f64_oracle(f64::from(x)) as f32;

                    if expected.is_finite() && expected.abs() >= f32::MIN_POSITIVE {
                        let ulp = ulp_diff_f32(s, expected);
                        assert!(
                            ulp <= 1,
                            "{} f32 exceeded 1 ULP: ulp={ulp} at x={x:e} (got={s:e}, oracle={expected:e})",
                            $name
                        );
                    }
                }
            }
        }};
    }

    check_f32_unary!("sqrt", BranchlessReal::sqrt, BranchlessReal::sqrt);
    check_f32_unary!("exp", BranchlessReal::exp, BranchlessReal::exp);
    check_f32_unary!("exp_m1", BranchlessReal::exp_m1, BranchlessReal::exp_m1);
    check_f32_unary!("exp_expm1.0", |v| BranchlessReal::exp_expm1(v).0, |v| {
        BranchlessReal::exp_expm1(v).0
    });
    check_f32_unary!("exp_expm1.1", |v| BranchlessReal::exp_expm1(v).1, |v| {
        BranchlessReal::exp_expm1(v).1
    });
    check_f32_unary!("ln", BranchlessReal::ln, BranchlessReal::ln);
    check_f32_unary!("ln_1p", BranchlessReal::ln_1p, BranchlessReal::ln_1p);
    check_f32_unary!("tanh", BranchlessReal::tanh, BranchlessReal::tanh);
    check_f32_unary!("tanh_sech2.0", |v| BranchlessReal::tanh_sech2(v).0, |v| {
        BranchlessReal::tanh_sech2(v).0
    });
    check_f32_unary!("tanh_sech2.1", |v| BranchlessReal::tanh_sech2(v).1, |v| {
        BranchlessReal::tanh_sech2(v).1
    });
    check_f32_unary!("sin", BranchlessReal::sin, BranchlessReal::sin);
    check_f32_unary!("cos", BranchlessReal::cos, BranchlessReal::cos);
    check_f32_unary!(
        "softplus",
        BranchlessReal::softplus,
        BranchlessReal::softplus
    );
    check_f32_unary!("sigmoid", BranchlessReal::sigmoid, BranchlessReal::sigmoid);
    check_f32_unary!("limexp", |v| BranchlessReal::limexp(v, 35.0), |v| {
        BranchlessReal::limexp(v, 35.0)
    });
    check_f32_unary!(
        "limexp_deriv",
        |v| BranchlessReal::limexp_with_deriv(v, 35.0).1,
        |v| BranchlessReal::limexp_with_deriv(v, 35.0).1
    );
    check_f32_unary!(
        "va_limexp",
        |v| BranchlessReal::va_limexp_with_deriv(v, 35.0).0,
        |v| BranchlessReal::va_limexp_with_deriv(v, 35.0).0
    );
    check_f32_unary!(
        "va_limexp_deriv",
        |v| BranchlessReal::va_limexp_with_deriv(v, 35.0).1,
        |v| BranchlessReal::va_limexp_with_deriv(v, 35.0).1
    );
    check_f32_unary!(
        "smooth_abs",
        |v| BranchlessReal::smooth_abs(v, 1.0e-3),
        |v| BranchlessReal::smooth_abs(v, 1.0e-3)
    );
    check_f32_unary!(
        "smooth_abs_vec",
        |v| BranchlessReal::smooth_abs_vec(v, BranchlessReal::constant_like(v, 1.0e-3)),
        |v| BranchlessReal::smooth_abs_vec(v, BranchlessReal::constant_like(v, 1.0e-3))
    );
    check_f32_unary!(
        "smooth_max",
        |v| BranchlessReal::smooth_max(v, BranchlessReal::constant_like(v, 0.25), 1.0e-3),
        |v| BranchlessReal::smooth_max(v, BranchlessReal::constant_like(v, 0.25), 1.0e-3)
    );
    check_f32_unary!(
        "smooth_min",
        |v| BranchlessReal::smooth_min(v, BranchlessReal::constant_like(v, -0.25), 1.0e-3),
        |v| BranchlessReal::smooth_min(v, BranchlessReal::constant_like(v, -0.25), 1.0e-3)
    );
    check_f32_unary!(
        "smooth_clamp",
        |v| BranchlessReal::smooth_clamp(
            v,
            BranchlessReal::constant_like(v, -1.5),
            BranchlessReal::constant_like(v, 2.5),
            1.0e-3
        ),
        |v| BranchlessReal::smooth_clamp(
            v,
            BranchlessReal::constant_like(v, -1.5),
            BranchlessReal::constant_like(v, 2.5),
            1.0e-3
        )
    );

    // 3) Masks, reductions, FixedWidthSimd, and masked load/store invariants.
    let m2 = Mask64x2::from_array([true, false]);
    assert!(m2.any() && !m2.all());
    assert!((m2 | !m2).all());
    assert!(!(m2 & !m2).any());
    assert_eq!((m2 ^ m2).to_array(), [false, false]);

    let m4 = Mask32x4::from_array([true, false, true, false]);
    assert!(m4.any() && !m4.all());
    assert!((m4 | !m4).all());

    let v4 = F64x4::from_array([-0.0, 0.0, f64::NAN, -2.5]);
    assert_eq!(v4.reduce_min(), -2.5);
    assert_eq!(v4.reduce_max().to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        F64x4::from_array([-0.0, 0.0, 1.0, 2.0])
            .reduce_min()
            .to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(F64x4::from_array([1.0, 2.0, 3.0, 4.0]).reduce_sum(), 10.0);
    assert_eq!(<F64x4 as FixedWidthSimd>::LANES, 4);
    assert_eq!(<F32x16 as FixedWidthSimd>::LANES, 16);

    let masked = F64x4::load_masked(&[10.0, 20.0], 2, -1.0);
    assert_eq!(masked.to_array(), [10.0, 20.0, -1.0, -1.0]);
    let mut dst_tail = [99.0_f64; 4];
    masked.store_masked(&mut dst_tail, 2);
    assert_eq!(dst_tail, [10.0, 20.0, 99.0, 99.0]);

    // 4) Default, F64x4::new, F64x8::from_halves / split, and distinct per-lane eps smooth ops.
    assert_eq!(F64x2::default().to_array(), [0.0; 2]);
    assert_eq!(F64x4::default().to_array(), [0.0; 4]);
    assert_eq!(F64x8::default().to_array(), [0.0; 8]);
    assert_eq!(F32x4::default().to_array(), [0.0; 4]);
    assert_eq!(F32x8::default().to_array(), [0.0; 8]);
    assert_eq!(F32x16::default().to_array(), [0.0; 16]);
    assert_eq!(PortableF64x2::default().to_array(), [0.0; 2]);
    assert_eq!(PortableF64x4::default().to_array(), [0.0; 4]);
    assert_eq!(PortableF64x8::default().to_array(), [0.0; 8]);
    assert_eq!(PortableF32x4::default().to_array(), [0.0; 4]);
    assert_eq!(PortableF32x8::default().to_array(), [0.0; 8]);
    assert_eq!(PortableF32x16::default().to_array(), [0.0; 16]);

    let lo = F64x4::new(1.0, 2.0, 3.0, 4.0);
    let hi = F64x4::new(5.0, 6.0, 7.0, 8.0);
    let wide = F64x8::from_halves(lo, hi);
    assert_eq!(wide.to_array(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    assert_eq!(wide.split(), (lo, hi));

    let p_lo = PortableF64x4::new(1.0, 2.0, 3.0, 4.0);
    let p_hi = PortableF64x4::new(5.0, 6.0, 7.0, 8.0);
    let p_wide = PortableF64x8::from_halves(p_lo, p_hi);
    assert_eq!(p_wide.to_array(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    assert_eq!(p_wide.split(), (p_lo, p_hi));

    // Per-lane varying eps smooth_clamp_vec matches scalar lane-by-lane bit-for-bit.
    let xv = F64x4::new(-2.0, 0.25, 1.5, 4.0);
    let epsv = F64x4::new(1.0e-6, 1.0e-4, 1.0e-2, 0.1);
    let clamped = xv.smooth_clamp_vec(F64x4::splat(-1.0), F64x4::splat(2.0), epsv);
    let c_arr = clamped.to_array();
    let x_arr = xv.to_array();
    let e_arr = epsv.to_array();

    for i in 0..4 {
        let s = x_arr[i].smooth_clamp_vec(-1.0, 2.0, e_arr[i]);
        assert_eq!(c_arr[i].to_bits(), s.to_bits());
    }
}

/// Composite branchless pipeline exercising all transcendentals and compact-model ops.
#[inline]
fn branchless_pipeline<T: BranchlessReal>(x: T) -> T {
    let eps = 1.0e-3;
    let c = x.smooth_clamp(x.constant_like(-3.0), x.constant_like(3.0), eps);
    let (sp, sig) = c.softplus_sigmoid();
    let (le, led) = (c * x.constant_like(2.5)).limexp_with_deriv(4.0);
    let (va, vad) = (c * x.constant_like(2.5)).va_limexp_with_deriv(4.0);
    let (s, co) = (x * x.constant_like(0.75)).sin_cos();
    let pos = (x.abs() + x.constant_like(0.25)).ln();
    let l1p = (c * x.constant_like(0.2)).ln_1p();
    let (ex, em1) = (c * x.constant_like(0.3)).exp_expm1();
    let sq = (x.abs() + x.one_like()).sqrt();
    let (th, s2) = c.tanh_sech2();
    let term = sp.mul_add(sig, (le + led + va + vad) * x.constant_like(1.0e-3));

    term + s.smooth_max(co, eps) + pos * x.constant_like(0.1) + l1p + ex + em1 + sq + th + s2
}

struct PipelineKernel<'a, S> {
    src: &'a [S],
    dst: &'a mut [S],
}

impl SimdKernel<f64> for PipelineKernel<'_, f64> {
    type Output = ();

    fn run<V: SimdVector<Scalar = f64>>(self) {
        V::for_each_chunk(self.src, self.dst, branchless_pipeline).unwrap();
    }
}

impl SimdKernel<f32> for PipelineKernel<'_, f32> {
    type Output = ();

    fn run<V: SimdVector<Scalar = f32>>(self) {
        V::for_each_chunk(self.src, self.dst, branchless_pipeline).unwrap();
    }
}

#[test]
fn one_million_vector_sha256_bit_identical_parity() {
    const N: usize = 1_000_000;

    // Verify our FIPS 180-4 SHA-256 against the standard NIST test vector ("abc").
    let mut nist = Sha256::new();
    nist.update(b"abc");
    assert_eq!(
        nist.finalize_hex(),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );

    // Deterministic LCG-driven input covering [-12, 12] + positive inputs for `ln`.
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next_unit = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let mant = (state >> 11) as f64 * (1.0 / ((1_u64 << 53) as f64));
        mant * 2.0 - 1.0
    };

    let xs64: Vec<f64> = (0..N).map(|_| next_unit() * 12.0).collect();
    let pos64: Vec<f64> = xs64.iter().map(|&v| v.abs() + 1.0e-3).collect();
    let xs32: Vec<f32> = xs64.iter().map(|&v| v as f32).collect();
    let pos32: Vec<f32> = pos64.iter().map(|&v| v as f32).collect();

    // 1) Composite 1M-element pipeline parity across scalar, PortableF64x4, F64x2/4/8, dispatch_simd_f64.
    let mut out_scalar = vec![0.0_f64; N];
    let mut out_port = vec![0.0_f64; N];
    let mut out_v2 = vec![0.0_f64; N];
    let mut out_v4 = vec![0.0_f64; N];
    let mut out_v8 = vec![0.0_f64; N];
    let mut out_disp = vec![0.0_f64; N];

    for (d, &x) in out_scalar.iter_mut().zip(&xs64) {
        *d = branchless_pipeline(x);
    }

    PortableF64x4::for_each_chunk(&xs64, &mut out_port, branchless_pipeline).unwrap();
    F64x2::for_each_chunk(&xs64, &mut out_v2, branchless_pipeline).unwrap();
    F64x4::for_each_chunk(&xs64, &mut out_v4, branchless_pipeline).unwrap();
    F64x8::for_each_chunk(&xs64, &mut out_v8, branchless_pipeline).unwrap();
    dispatch_simd_f64(PipelineKernel {
        src: &xs64,
        dst: &mut out_disp,
    });

    let hash_slice_f64 = |xs: &[f64]| {
        let mut h = Sha256::new();
        h.update_f64_slice(xs);
        h.finalize_hex()
    };

    let h_scalar = hash_slice_f64(&out_scalar);
    let h_port = hash_slice_f64(&out_port);
    let h_v2 = hash_slice_f64(&out_v2);
    let h_v4 = hash_slice_f64(&out_v4);
    let h_v8 = hash_slice_f64(&out_v8);
    let h_disp = hash_slice_f64(&out_disp);

    eprintln!(
        "[BS35] backend={:?} 1M f64 pipeline SHA-256={h_scalar}",
        active_backend()
    );

    assert_eq!(h_port, h_scalar, "PortableF64x4 SHA-256 mismatch");
    assert_eq!(h_v2, h_scalar, "F64x2 SHA-256 mismatch");
    assert_eq!(h_v4, h_scalar, "F64x4 SHA-256 mismatch");
    assert_eq!(h_v8, h_scalar, "F64x8 SHA-256 mismatch");
    assert_eq!(h_disp, h_scalar, "dispatch_simd_f64 SHA-256 mismatch");

    // 2) 1M-element bit-identical parity between `lanes` (`F64x4`) and `broomstick_simd::elem`.
    let mut elem_a = vec![0.0_f64; N];
    let mut elem_b = vec![0.0_f64; N];
    let mut lane_a = vec![0.0_f64; N];
    let mut lane_b = vec![0.0_f64; N];

    elem::exp_into(&xs64, &mut elem_a).unwrap();
    F64x4::for_each_chunk(&xs64, &mut lane_a, BranchlessReal::exp).unwrap();
    assert_eq!(
        hash_slice_f64(&lane_a),
        hash_slice_f64(&elem_a),
        "1M exp f64 vs elem"
    );

    elem::expm1_into(&xs64, &mut elem_a).unwrap();
    F64x4::for_each_chunk(&xs64, &mut lane_a, BranchlessReal::exp_m1).unwrap();
    assert_eq!(
        hash_slice_f64(&lane_a),
        hash_slice_f64(&elem_a),
        "1M exp_m1 f64 vs elem"
    );

    elem::ln_into(&pos64, &mut elem_a).unwrap();
    F64x4::for_each_chunk(&pos64, &mut lane_a, BranchlessReal::ln).unwrap();
    assert_eq!(
        hash_slice_f64(&lane_a),
        hash_slice_f64(&elem_a),
        "1M ln f64 vs elem"
    );

    elem::ln_1p_into(&pos64, &mut elem_a).unwrap();
    F64x4::for_each_chunk(&pos64, &mut lane_a, BranchlessReal::ln_1p).unwrap();
    assert_eq!(
        hash_slice_f64(&lane_a),
        hash_slice_f64(&elem_a),
        "1M ln_1p f64 vs elem"
    );

    elem::tanh_into(&xs64, &mut elem_a).unwrap();
    F64x4::for_each_chunk(&xs64, &mut lane_a, BranchlessReal::tanh).unwrap();
    assert_eq!(
        hash_slice_f64(&lane_a),
        hash_slice_f64(&elem_a),
        "1M tanh f64 vs elem"
    );

    elem::sin_cos_into(&xs64, &mut elem_a, &mut elem_b).unwrap();
    for (ci, chunk) in xs64.as_chunks::<4>().0.iter().enumerate() {
        let (s, c) = F64x4::from_array(*chunk).sin_cos();
        s.store_unaligned(&mut lane_a[ci * 4..]);
        c.store_unaligned(&mut lane_b[ci * 4..]);
    }
    assert_eq!(
        hash_slice_f64(&lane_a),
        hash_slice_f64(&elem_a),
        "1M sin f64 vs elem"
    );
    assert_eq!(
        hash_slice_f64(&lane_b),
        hash_slice_f64(&elem_b),
        "1M cos f64 vs elem"
    );

    elem::limexp_into(&xs64, &mut elem_a, 5.0).unwrap();
    F64x4::for_each_chunk(&xs64, &mut lane_a, |v| v.limexp(5.0)).unwrap();
    assert_eq!(
        hash_slice_f64(&lane_a),
        hash_slice_f64(&elem_a),
        "1M limexp f64 vs elem"
    );

    elem::softplus_sigmoid_into(&xs64, &mut elem_a, &mut elem_b).unwrap();
    for (ci, chunk) in xs64.as_chunks::<4>().0.iter().enumerate() {
        let (sp, sig) = F64x4::from_array(*chunk).softplus_sigmoid();
        sp.store_unaligned(&mut lane_a[ci * 4..]);
        sig.store_unaligned(&mut lane_b[ci * 4..]);
    }
    assert_eq!(
        hash_slice_f64(&lane_a),
        hash_slice_f64(&elem_a),
        "1M softplus f64 vs elem"
    );
    assert_eq!(
        hash_slice_f64(&lane_b),
        hash_slice_f64(&elem_b),
        "1M sigmoid f64 vs elem"
    );

    elem::exp_expm1_into(&xs64, &mut elem_a, &mut elem_b).unwrap();
    for (ci, chunk) in xs64.as_chunks::<4>().0.iter().enumerate() {
        let (e, m) = F64x4::from_array(*chunk).exp_expm1();
        e.store_unaligned(&mut lane_a[ci * 4..]);
        m.store_unaligned(&mut lane_b[ci * 4..]);
    }
    assert_eq!(
        hash_slice_f64(&lane_a),
        hash_slice_f64(&elem_a),
        "1M exp_expm1.exp f64 vs elem"
    );
    assert_eq!(
        hash_slice_f64(&lane_b),
        hash_slice_f64(&elem_b),
        "1M exp_expm1.expm1 f64 vs elem"
    );

    elem::tanh_sech2_into(&xs64, &mut elem_a, &mut elem_b).unwrap();
    for (ci, chunk) in xs64.as_chunks::<4>().0.iter().enumerate() {
        let (t, s2) = F64x4::from_array(*chunk).tanh_sech2();
        t.store_unaligned(&mut lane_a[ci * 4..]);
        s2.store_unaligned(&mut lane_b[ci * 4..]);
    }
    assert_eq!(
        hash_slice_f64(&lane_a),
        hash_slice_f64(&elem_a),
        "1M tanh_sech2.tanh f64 vs elem"
    );
    assert_eq!(
        hash_slice_f64(&lane_b),
        hash_slice_f64(&elem_b),
        "1M tanh_sech2.sech2 f64 vs elem"
    );

    // 3) 1M-element f32 pipeline parity across scalar, PortableF32x8, F32x4/8/16, dispatch_simd_f32 + elem.
    let mut o32_s = vec![0.0_f32; N];
    let mut o32_p = vec![0.0_f32; N];
    let mut o32_4 = vec![0.0_f32; N];
    let mut o32_8 = vec![0.0_f32; N];
    let mut o32_16 = vec![0.0_f32; N];
    let mut o32_d = vec![0.0_f32; N];

    for (d, &x) in o32_s.iter_mut().zip(&xs32) {
        *d = branchless_pipeline(x);
    }

    PortableF32x8::for_each_chunk(&xs32, &mut o32_p, branchless_pipeline).unwrap();
    F32x4::for_each_chunk(&xs32, &mut o32_4, branchless_pipeline).unwrap();
    F32x8::for_each_chunk(&xs32, &mut o32_8, branchless_pipeline).unwrap();
    F32x16::for_each_chunk(&xs32, &mut o32_16, branchless_pipeline).unwrap();
    dispatch_simd_f32(PipelineKernel {
        src: &xs32,
        dst: &mut o32_d,
    });

    let hash_slice_f32 = |xs: &[f32]| {
        let mut h = Sha256::new();
        h.update_f32_slice(xs);
        h.finalize_hex()
    };

    let h32_s = hash_slice_f32(&o32_s);
    eprintln!("[BS35] 1M f32 pipeline SHA-256={h32_s}");

    assert_eq!(
        hash_slice_f32(&o32_p),
        h32_s,
        "PortableF32x8 SHA-256 mismatch"
    );
    assert_eq!(hash_slice_f32(&o32_4), h32_s, "F32x4 SHA-256 mismatch");
    assert_eq!(hash_slice_f32(&o32_8), h32_s, "F32x8 SHA-256 mismatch");
    assert_eq!(hash_slice_f32(&o32_16), h32_s, "F32x16 SHA-256 mismatch");
    assert_eq!(
        hash_slice_f32(&o32_d),
        h32_s,
        "dispatch_simd_f32 SHA-256 mismatch"
    );

    let mut e32_a = vec![0.0_f32; N];
    let mut e32_b = vec![0.0_f32; N];
    let mut l32_a = vec![0.0_f32; N];
    let mut l32_b = vec![0.0_f32; N];
    elem::exp_into(&xs32, &mut e32_a).unwrap();
    F32x8::for_each_chunk(&xs32, &mut l32_a, BranchlessReal::exp).unwrap();
    assert_eq!(
        hash_slice_f32(&l32_a),
        hash_slice_f32(&e32_a),
        "1M exp f32 vs elem"
    );

    elem::ln_into(&pos32, &mut e32_a).unwrap();
    F32x8::for_each_chunk(&pos32, &mut l32_a, BranchlessReal::ln).unwrap();
    assert_eq!(
        hash_slice_f32(&l32_a),
        hash_slice_f32(&e32_a),
        "1M ln f32 vs elem"
    );

    elem::exp_expm1_into(&xs32, &mut e32_a, &mut e32_b).unwrap();
    for (ci, chunk) in xs32.as_chunks::<8>().0.iter().enumerate() {
        let (e, m) = F32x8::from_array(*chunk).exp_expm1();
        e.store_unaligned(&mut l32_a[ci * 8..]);
        m.store_unaligned(&mut l32_b[ci * 8..]);
    }
    assert_eq!(
        hash_slice_f32(&l32_a),
        hash_slice_f32(&e32_a),
        "1M exp_expm1.exp f32 vs elem"
    );
    assert_eq!(
        hash_slice_f32(&l32_b),
        hash_slice_f32(&e32_b),
        "1M exp_expm1.expm1 f32 vs elem"
    );

    elem::tanh_sech2_into(&xs32, &mut e32_a, &mut e32_b).unwrap();
    for (ci, chunk) in xs32.as_chunks::<8>().0.iter().enumerate() {
        let (t, s2) = F32x8::from_array(*chunk).tanh_sech2();
        t.store_unaligned(&mut l32_a[ci * 8..]);
        s2.store_unaligned(&mut l32_b[ci * 8..]);
    }
    assert_eq!(
        hash_slice_f32(&l32_a),
        hash_slice_f32(&e32_a),
        "1M tanh_sech2.tanh f32 vs elem"
    );
    assert_eq!(
        hash_slice_f32(&l32_b),
        hash_slice_f32(&e32_b),
        "1M tanh_sech2.sech2 f32 vs elem"
    );
}

#[test]
fn scan_query_pyramid_and_nt_copy_parity_and_edge_cases() {
    // 1) Empty and all-NaN edge cases.
    assert_eq!(argmin::<f64>(&[]), None);
    assert_eq!(argmax::<f64>(&[]), None);
    assert_eq!(argmin_argmax::<f64>(&[]), None);
    assert_eq!(argmin::<f32>(&[]), None);
    assert_eq!(argmax::<f32>(&[]), None);
    assert_eq!(argmin_argmax::<f32>(&[]), None);

    let all_nan64 = vec![f64::NAN; 37];
    let all_nan32 = vec![f32::NAN; 37];
    assert_eq!(argmin(&all_nan64), None);
    assert_eq!(argmax(&all_nan64), None);
    assert_eq!(argmin_argmax(&all_nan64), None);
    assert_eq!(argmin(&all_nan32), None);
    assert_eq!(argmax(&all_nan32), None);
    assert_eq!(argmin_argmax(&all_nan32), None);
    assert_eq!(
        classify_counts(&all_nan64),
        ClassifyCounts {
            nan: 37,
            ..Default::default()
        }
    );

    // 2) First-occurrence tie breaking and signed zeros.
    let ties = [f64::NAN, 5.0, -2.0, 5.0, -2.0, 1.0, -2.0, 5.0, 0.0, -0.0];
    assert_eq!(argmin(&ties), Some((2, -2.0)));
    assert_eq!(argmax(&ties), Some((1, 5.0)));

    let zeros_pos_first = [0.0_f64, -0.0];
    let zeros_neg_first = [-0.0_f64, 0.0];
    assert_eq!(argmin(&zeros_pos_first).unwrap().0, 0);
    assert_eq!(
        argmin(&zeros_pos_first).unwrap().1.to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(argmin(&zeros_neg_first).unwrap().0, 0);
    assert_eq!(
        argmin(&zeros_neg_first).unwrap().1.to_bits(),
        (-0.0_f64).to_bits()
    );

    // 3) Exhaustive unaligned lengths 0..=131 parity vs portable scalar for f64 and f32.
    let specials64 = [
        -12.5_f64,
        0.0,
        -0.0,
        f64::from_bits(1),
        -f64::from_bits(7),
        f64::MIN_POSITIVE,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        42.0,
        -12.5,
        42.0,
    ];

    for len in 0..=131 {
        let data64: Vec<f64> = (0..len)
            .map(|i| {
                if i % 13 == 0 {
                    specials64[i % specials64.len()]
                } else {
                    ((i as f64) * 0.31 - 5.0).sin() * 10.0
                }
            })
            .collect();

        let am_s = argmin(&data64);
        let am_p = scan_portable::argmin_f64(&data64);
        assert_eq!(
            am_s.map(|(i, v)| (i, v.to_bits())),
            am_p.map(|(i, v)| (i, v.to_bits()))
        );

        let ax_s = argmax(&data64);
        let ax_p = scan_portable::argmax_f64(&data64);
        assert_eq!(
            ax_s.map(|(i, v)| (i, v.to_bits())),
            ax_p.map(|(i, v)| (i, v.to_bits()))
        );

        let mm_s = argmin_argmax(&data64);
        let mm_p = scan_portable::argmin_argmax_f64(&data64);
        assert_eq!(
            mm_s.map(|((i0, v0), (i1, v1))| ((i0, v0.to_bits()), (i1, v1.to_bits()))),
            mm_p.map(|((i0, v0), (i1, v1))| ((i0, v0.to_bits()), (i1, v1.to_bits())))
        );
        assert_eq!(
            is_strictly_increasing(&data64),
            scan_portable::is_strictly_increasing_f64(&data64)
        );

        assert_eq!(
            classify_counts(&data64),
            scan_portable::classify_counts_f64(&data64)
        );

        if len > 0 {
            for bs in [1, 2, 3, 7, 8, 16, 31] {
                let nb = len.div_ceil(bs);
                let mut d_s = vec![
                    BlockMinMax {
                        first: 0.0,
                        min: 0.0,
                        max: 0.0,
                        last: 0.0,
                    };
                    nb
                ];
                let mut d_p = d_s.clone();

                assert_eq!(block_min_max_into(&data64, bs, &mut d_s).unwrap(), nb);
                assert_eq!(scan_portable::block_min_max_f64(&data64, bs, &mut d_p), nb);

                for (a, b) in d_s.iter().zip(&d_p) {
                    assert_bits_or_nan_f64(a.first, b.first, "block first f64");
                    assert_bits_or_nan_f64(a.min, b.min, "block min f64");
                    assert_bits_or_nan_f64(a.max, b.max, "block max f64");
                    assert_bits_or_nan_f64(a.last, b.last, "block last f64");
                }
            }

            for buckets in [1, 3, 17, 64, 150] {
                let mut d_s = vec![
                    BlockMinMax {
                        first: 0.0,
                        min: 0.0,
                        max: 0.0,
                        last: 0.0,
                    };
                    buckets
                ];
                let mut d_p = d_s.clone();

                let w_s = bucket_min_max_into(&data64, &mut d_s).unwrap();
                let w_p = scan_portable::bucket_min_max_f64(&data64, &mut d_p);
                assert_eq!(w_s, w_p);

                for (a, b) in d_s[..w_s].iter().zip(&d_p[..w_p]) {
                    assert_bits_or_nan_f64(a.first, b.first, "bucket first f64");
                    assert_bits_or_nan_f64(a.min, b.min, "bucket min f64");
                    assert_bits_or_nan_f64(a.max, b.max, "bucket max f64");
                    assert_bits_or_nan_f64(a.last, b.last, "bucket last f64");
                }
            }
        }

        let data32: Vec<f32> = data64.iter().map(|&v| v as f32).collect();
        assert_eq!(
            argmin(&data32).map(|(i, v)| (i, v.to_bits())),
            scan_portable::argmin_f32(&data32).map(|(i, v)| (i, v.to_bits()))
        );
        assert_eq!(
            argmax(&data32).map(|(i, v)| (i, v.to_bits())),
            scan_portable::argmax_f32(&data32).map(|(i, v)| (i, v.to_bits()))
        );
        assert_eq!(
            argmin_argmax(&data32)
                .map(|((i0, v0), (i1, v1))| ((i0, v0.to_bits()), (i1, v1.to_bits()))),
            scan_portable::argmin_argmax_f32(&data32)
                .map(|((i0, v0), (i1, v1))| ((i0, v0.to_bits()), (i1, v1.to_bits())))
        );
        assert_eq!(
            is_strictly_increasing(&data32),
            scan_portable::is_strictly_increasing_f32(&data32)
        );
        assert_eq!(
            classify_counts(&data32),
            scan_portable::classify_counts_f32(&data32)
        );

        if len > 0 {
            let nb = len.div_ceil(17);
            let mut d_s = vec![
                BlockMinMax {
                    first: 0.0_f32,
                    min: 0.0,
                    max: 0.0,
                    last: 0.0,
                };
                nb
            ];
            let mut d_p = d_s.clone();

            assert_eq!(block_min_max_into(&data32, 17, &mut d_s).unwrap(), nb);
            assert_eq!(scan_portable::block_min_max_f32(&data32, 17, &mut d_p), nb);

            for (a, b) in d_s.iter().zip(&d_p) {
                assert_bits_or_nan_f32(a.first, b.first, "block first f32");
                assert_bits_or_nan_f32(a.min, b.min, "block min f32");
                assert_bits_or_nan_f32(a.max, b.max, "block max f32");
                assert_bits_or_nan_f32(a.last, b.last, "block last f32");
            }
        }
    }

    // 4) All-normal and all-zero fast paths in classify_counts.
    let all_norm64 = vec![1.5_f64; 1029];
    assert_eq!(
        classify_counts(&all_norm64),
        ClassifyCounts {
            finite: 1029,
            ..Default::default()
        }
    );
    let all_zero64 = vec![-0.0_f64; 1029];
    assert_eq!(
        classify_counts(&all_zero64),
        ClassifyCounts {
            finite: 1029,
            zero: 1029,
            ..Default::default()
        }
    );

    // 5) Error atomicity for block_min_max_into, bucket_min_max_into, nt_copy.
    let sentinel = BlockMinMax {
        first: 99.0_f64,
        min: 99.0,
        max: 99.0,
        last: 99.0,
    };
    let mut dst_small = [sentinel; 2];

    assert_eq!(
        block_min_max_into(&[1.0_f64; 5], 0, &mut dst_small),
        Err(LengthMismatch {
            expected: 1,
            actual: 0
        })
    );
    assert_eq!(
        block_min_max_into(&[1.0_f64; 5], 2, &mut dst_small),
        Err(LengthMismatch {
            expected: 3,
            actual: 2
        })
    );
    assert_eq!(dst_small, [sentinel; 2]);
    assert_eq!(
        bucket_min_max_into(&[1.0_f64; 3], &mut []),
        Err(LengthMismatch {
            expected: 1,
            actual: 0
        })
    );
    assert_eq!(bucket_min_max_into::<f64>(&[], &mut []), Ok(0));

    // 6) nt_copy across small, cached (< 16 MiB), streaming (>= 16 MiB), unaligned sub-slices, ZSTs, and mismatch.
    let big_src: Vec<u64> = (0..131_077_u64)
        .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .collect();
    let mut big_dst = vec![0_u64; big_src.len()];
    nt_copy(&big_src, &mut big_dst).unwrap();
    assert_eq!(big_dst, big_src);

    // Unaligned sub-slices exercising prefix + body + suffix copy.
    let mut unaligned_dst = vec![0_u64; big_src.len()];
    nt_copy(
        &big_src[1..big_src.len() - 3],
        &mut unaligned_dst[3..big_src.len() - 1],
    )
    .unwrap();
    assert_eq!(
        unaligned_dst[3..big_src.len() - 1],
        big_src[1..big_src.len() - 3]
    );

    // Above 16 MiB streaming threshold (`2_097_157 * 8` bytes > 16 MiB) exercising the hardware NT path.
    let nt_len = 2_097_157usize;
    let nt_src: Vec<u64> = (0..nt_len as u64)
        .map(|i| i.wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .collect();
    let mut nt_dst = vec![0_u64; nt_len];
    nt_copy(&nt_src[1..nt_len - 2], &mut nt_dst[2..nt_len - 1]).unwrap();
    assert_eq!(nt_dst[2..nt_len - 1], nt_src[1..nt_len - 2]);

    // ZST copy and mismatch atomicity.
    let mut zst_dst = [(); 16];
    nt_copy(&[(); 16], &mut zst_dst).unwrap();
    let mut small_dst = [7_u32; 4];
    assert_eq!(
        nt_copy(&[1_u32; 3], &mut small_dst),
        Err(LengthMismatch {
            expected: 3,
            actual: 4
        })
    );
    assert_eq!(small_dst, [7_u32; 4]);
}

#[test]
fn warm_simd_lanes_and_scan_zero_alloc() {
    let n = 4096usize;
    let src64: Vec<f64> = (0..n)
        .map(|i| ((i as f64) * 0.013 - 10.0).sin() * 3.0)
        .collect();
    let mut dst64 = vec![0.0_f64; n];
    let src32: Vec<f32> = src64.iter().map(|&v| v as f32).collect();
    let mut dst32 = vec![0.0_f32; n];
    let mut blocks64 = vec![
        BlockMinMax {
            first: 0.0_f64,
            min: 0.0,
            max: 0.0,
            last: 0.0,
        };
        n.div_ceil(64)
    ];
    let mut buckets64 = vec![
        BlockMinMax {
            first: 0.0_f64,
            min: 0.0,
            max: 0.0,
            last: 0.0,
        };
        256
    ];
    let big_src = vec![1.25_f64; 16_384];
    let mut big_dst = vec![0.0_f64; 16_384];
    let inc64: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let mut scaled64 = src64.clone();
    let mut scaled32 = src32.clone();
    let mut ref_scale32 = vec![0.0_f32; n];
    scale_into(&src32, &mut ref_scale32, 0.375).unwrap();

    assert_zero_alloc(|| {
        F64x2::for_each_chunk(&src64, &mut dst64, branchless_pipeline).unwrap();
        F64x4::for_each_chunk(&src64, &mut dst64, branchless_pipeline).unwrap();
        F64x8::for_each_chunk(&src64, &mut dst64, branchless_pipeline).unwrap();
        dispatch_simd_f64(PipelineKernel {
            src: &src64,
            dst: &mut dst64,
        });

        F32x4::for_each_chunk(&src32, &mut dst32, branchless_pipeline).unwrap();
        F32x8::for_each_chunk(&src32, &mut dst32, branchless_pipeline).unwrap();
        F32x16::for_each_chunk(&src32, &mut dst32, branchless_pipeline).unwrap();
        dispatch_simd_f32(PipelineKernel {
            src: &src32,
            dst: &mut dst32,
        });

        scale_assign_into(&mut scaled64, 0.375);
        scale_assign_into(&mut scaled32, 0.375);
        axpy_out_into(2.0, &src64, &inc64, &mut dst64).unwrap();
        axpby_into(2.0, &src64, 1.0, &inc64, &mut dst64).unwrap();

        let _ = argmin(&src64);
        let _ = argmax(&src64);
        let _ = argmin_argmax(&src64);
        let _ = is_strictly_increasing(&inc64);
        let _ = classify_counts(&src64);
        let _ = block_min_max_into(&src64, 64, &mut blocks64).unwrap();
        let _ = bucket_min_max_into(&src64, &mut buckets64).unwrap();
        nt_copy(&big_src, &mut big_dst).unwrap();
    });

    for (a, b) in scaled32.iter().zip(&ref_scale32) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn block_min_max_waveform_pyramid_throughput() {
    let n = 4_194_304usize; // 32 MiB f64 waveform
    let block_size = 256usize;
    let src: Vec<f64> = (0..n)
        .map(|i| ((i as f64) * 0.001_37).sin() + 0.25 * ((i as f64) * 0.031).cos())
        .collect();
    let mut dst = vec![
        BlockMinMax {
            first: 0.0_f64,
            min: 0.0,
            max: 0.0,
            last: 0.0,
        };
        n.div_ceil(block_size)
    ];

    // Warm up caches/pages.
    let written = block_min_max_into(&src, block_size, &mut dst).unwrap();
    assert_eq!(written, n / block_size);

    let iters = if cfg!(debug_assertions) {
        1usize
    } else {
        16usize
    };
    let t0 = Instant::now();

    for _ in 0..iters {
        let w = block_min_max_into(&src, block_size, &mut dst).unwrap();
        std::hint::black_box(w);
        std::hint::black_box(dst[0]);
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let total_bytes = (n * core::mem::size_of::<f64>() * iters) as f64;
    let gb_per_sec = total_bytes / (elapsed * 1.0e9);

    eprintln!(
        "[BS35] block_min_max_into(f64, n={n}, block={block_size}, iters={iters}): {gb_per_sec:.2} GB/s"
    );

    #[cfg(not(debug_assertions))]
    assert!(
        gb_per_sec >= 3.0,
        "expected >= 3.0 GB/s in release mode, measured {gb_per_sec:.2} GB/s"
    );
}

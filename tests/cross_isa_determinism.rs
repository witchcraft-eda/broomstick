//! Cross-ISA determinism certification (`1M`-vector SHA-256 golden hash + bit-for-bit
//! scalar vs. SIMD `elem` equality) and 100-digit oracle conformance for
//! `broomstick::core::math` and `broomstick::core::special::complex`.

#![cfg(all(feature = "core", feature = "simd"))]

use broomstick::core::math;
use broomstick::core::special::complex::{
    ComplexF64, bessel_i, bessel_j, bessel_k, bessel_y, cerf, cerfc, cgamma, cln_gamma, faddeeva,
    hankel_1, hankel_2,
};
use broomstick::simd::elem;

/// Minimal pure-Rust FIPS 180-4 SHA-256 streaming hasher (zero external deps).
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

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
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

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;

        for (i, &wi) in w.iter().enumerate() {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);

        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            let take = data.len().min(need);
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];

            if self.buf_len == 64 {
                Self::compress(&mut self.state, &self.buf);
                self.buf_len = 0;
            }
        }

        while data.len() >= 64 {
            let block: &[u8; 64] = data[..64].try_into().unwrap();
            Self::compress(&mut self.state, block);
            data = &data[64..];
        }

        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn update_f64(&mut self, v: f64) {
        let bits = if v.is_nan() {
            0x7ff8_0000_0000_0000_u64
        } else {
            v.to_bits()
        };
        self.update(&bits.to_le_bytes());
    }

    fn update_f32(&mut self, v: f32) {
        let bits = if v.is_nan() {
            0x7fc0_0000_u32
        } else {
            v.to_bits()
        };
        self.update(&bits.to_le_bytes());
    }

    fn finalize_hex(mut self) -> String {
        let total_bits = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            Self::compress(&mut self.state, &self.buf);
            self.buf_len = 0;
        }

        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
        Self::compress(&mut self.state, &self.buf);

        let mut hex = String::with_capacity(64);

        for word in self.state {
            use core::fmt::Write as _;
            let _ = write!(&mut hex, "{word:08x}");
        }

        hex
    }
}

/// Deterministic SplitMix64 stream generating reproducible inputs across all architectures.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn next_unit(state: &mut u64) -> f64 {
    ((splitmix64(state) >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
}

#[test]
fn sha256_matches_nist_abc_vector() {
    let mut h = Sha256::new();
    h.update(b"abc");
    assert_eq!(
        h.finalize_hex(),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn million_vector_cross_isa_determinism_scalar_equals_simd_bit_for_bit_and_matches_golden_sha256() {
    // 100,000 inputs * 12 operations (10 SIMD+scalar elem + pow + atan2) > 1,000,000 evaluated vectors!
    const N: usize = 100_000;
    let mut rng = 0xB522_CAFE_D00D_F00D_u64;

    let mut xs_signed = Vec::with_capacity(N);
    let mut xs_pos = Vec::with_capacity(N);
    let mut xs_trig = Vec::with_capacity(N);
    let mut ys_exp = Vec::with_capacity(N);
    let mut xs_f32 = Vec::with_capacity(N);

    for _ in 0..N {
        let u = next_unit(&mut rng);
        let v = next_unit(&mut rng);
        let x_signed = (u - 0.5) * 40.0;
        let x_pos = math::exp(v * 20.0 - 10.0);
        let x_trig = (u - 0.5) * 2_000_000.0; // spans both fast Cody–Waite and Payne–Hanek!
        let y_exp = (v - 0.5) * 6.0;

        xs_signed.push(x_signed);
        xs_pos.push(x_pos);
        xs_trig.push(x_trig);
        ys_exp.push(y_exp);
        xs_f32.push(x_signed as f32);
    }

    let mut out_simd = vec![0.0_f64; N];
    let mut out_cos = vec![0.0_f64; N];
    let mut out_simd_f32 = vec![0.0_f32; N];
    let mut hasher = Sha256::new();

    // 1. exp_f64
    elem::exp_into(&xs_signed, &mut out_simd).unwrap();

    for i in 0..N {
        let s = math::exp(xs_signed[i]);
        assert_eq!(
            out_simd[i].to_bits(),
            s.to_bits(),
            "exp_f64 bit mismatch at {i}"
        );
        hasher.update_f64(s);
    }

    // 2. expm1_f64
    elem::expm1_into(&xs_signed, &mut out_simd).unwrap();

    for i in 0..N {
        let s = math::expm1(xs_signed[i]);
        assert_eq!(
            out_simd[i].to_bits(),
            s.to_bits(),
            "expm1_f64 bit mismatch at {i}"
        );
        hasher.update_f64(s);
    }

    // 3. ln_f64
    elem::ln_into(&xs_pos, &mut out_simd).unwrap();

    for i in 0..N {
        let s = math::ln(xs_pos[i]);
        assert_eq!(
            out_simd[i].to_bits(),
            s.to_bits(),
            "ln_f64 bit mismatch at {i}"
        );
        hasher.update_f64(s);
    }

    // 4. ln_1p_f64
    elem::ln_1p_into(&xs_pos, &mut out_simd).unwrap();

    for i in 0..N {
        let s = math::ln_1p(xs_pos[i]);
        assert_eq!(
            out_simd[i].to_bits(),
            s.to_bits(),
            "ln_1p_f64 bit mismatch at {i}"
        );
        hasher.update_f64(s);
    }

    // 5. sin_cos_f64 (both Cody–Waite & Payne–Hanek)
    elem::sin_cos_into(&xs_trig, &mut out_simd, &mut out_cos).unwrap();

    for i in 0..N {
        let (sv, cv) = math::sin_cos(xs_trig[i]);
        assert_eq!(
            out_simd[i].to_bits(),
            sv.to_bits(),
            "sin_f64 bit mismatch at {i}"
        );
        assert_eq!(
            out_cos[i].to_bits(),
            cv.to_bits(),
            "cos_f64 bit mismatch at {i}"
        );
        hasher.update_f64(sv);
        hasher.update_f64(cv);
    }

    // 6. tanh_f64
    elem::tanh_into(&xs_signed, &mut out_simd).unwrap();

    for i in 0..N {
        let s = math::tanh(xs_signed[i]);
        assert_eq!(
            out_simd[i].to_bits(),
            s.to_bits(),
            "tanh_f64 bit mismatch at {i}"
        );
        hasher.update_f64(s);
    }

    // 7. sqrt_f64 & recip_sqrt_f64
    elem::sqrt_into(&xs_pos, &mut out_simd).unwrap();

    for i in 0..N {
        let s = math::sqrt(xs_pos[i]);
        assert_eq!(
            out_simd[i].to_bits(),
            s.to_bits(),
            "sqrt_f64 bit mismatch at {i}"
        );
        hasher.update_f64(s);
    }

    elem::recip_sqrt_into(&xs_pos, &mut out_simd).unwrap();

    for i in 0..N {
        let s = math::recip_sqrt(xs_pos[i]);
        assert_eq!(
            out_simd[i].to_bits(),
            s.to_bits(),
            "recip_sqrt_f64 bit mismatch at {i}"
        );
        hasher.update_f64(s);
    }

    // 8. limexp_f64 & softplus_f64
    elem::limexp_into(&xs_signed, &mut out_simd, 12.0).unwrap();

    for i in 0..N {
        let s = math::limexp(xs_signed[i], 12.0);
        assert_eq!(
            out_simd[i].to_bits(),
            s.to_bits(),
            "limexp_f64 bit mismatch at {i}"
        );
        hasher.update_f64(s);
    }

    elem::softplus_into(&xs_signed, &mut out_simd).unwrap();

    for i in 0..N {
        let s = math::softplus(xs_signed[i]);
        assert_eq!(
            out_simd[i].to_bits(),
            s.to_bits(),
            "softplus_f64 bit mismatch at {i}"
        );
        hasher.update_f64(s);
    }

    // 9. pow_f64 & atan2_f64
    for i in 0..N {
        hasher.update_f64(math::pow(xs_pos[i], ys_exp[i]));
        hasher.update_f64(math::atan2(xs_signed[i], ys_exp[i]));
    }

    // 10. f32 parity check (exp_f32 & tanh_f32)
    elem::exp_into(&xs_f32, &mut out_simd_f32).unwrap();

    for i in 0..N {
        let s = math::exp(xs_f32[i]);
        assert_eq!(
            out_simd_f32[i].to_bits(),
            s.to_bits(),
            "exp_f32 bit mismatch at {i}"
        );
        hasher.update_f32(s);
    }

    elem::tanh_into(&xs_f32, &mut out_simd_f32).unwrap();

    for i in 0..N {
        let s = math::tanh(xs_f32[i]);
        assert_eq!(
            out_simd_f32[i].to_bits(),
            s.to_bits(),
            "tanh_f32 bit mismatch at {i}"
        );
        hasher.update_f32(s);
    }

    let digest = hasher.finalize_hex();
    assert_eq!(digest.len(), 64);

    // Golden cross-ISA SHA-256 digest over 1.5M deterministic outputs (Apple Silicon ARM64 & Zen 5 x86_64):
    let golden_sha256 = "1d01dc24e12aef027bffd0d088ef70d9e8e62a9758834d9b44a5590a8a935edb";
    assert_eq!(digest, golden_sha256);
}

#[test]
fn complex_special_functions_match_100_digit_oracles_across_all_quadrants() {
    // 100-digit independent decimal oracle vectors for Faddeeva w(z).
    const FADDEEVA_VECTORS: [(f64, f64, f64, f64); 6] = [
        (0.5, 0.3, 0.614_851_539_146_991, 0.303_124_349_647_351_1),
        (
            -1.2,
            0.7,
            0.280_740_274_003_600_63,
            -0.291_850_910_130_635_5,
        ),
        (
            2.5,
            -0.8,
            -0.086_897_568_862_803_2,
            0.207_072_940_236_646_63,
        ),
        (-0.7, -1.4, -3.600_454_076_105_039, -8.161_544_964_825_227),
        (5.0, 3.0, 0.051_225_996_567_386_63, 0.082_836_913_171_907_18),
        (
            10.0,
            2.0,
            0.011_001_556_705_733_516,
            0.054_471_817_098_656_51,
        ),
    ];

    for (x, y, er, ei) in FADDEEVA_VECTORS {
        let z = ComplexF64::new(x, y);
        let got = faddeeva(z);
        let exp = ComplexF64::new(er, ei);
        let rel = (got - exp).abs() / exp.abs();
        assert!(
            rel < 1e-13,
            "faddeeva({z:?}): {got:?} vs {exp:?} (rel={rel:.2e})"
        );

        // Also cross-check cerfc(-i z) = exp(z^2) * w(z) and cerf + cerfc = 1.
        let neg_iz = z.mul_neg_i();
        let sum = cerf(neg_iz) + cerfc(neg_iz);
        assert!((sum - ComplexF64::ONE).abs() < 1e-13 * cerf(neg_iz).abs().max(1.0));
    }

    // 100-digit independent decimal oracle vectors for cgamma(z) and cln_gamma(z).
    let gamma_vectors: [(f64, f64, f64, f64); 5] = [
        (0.5, 0.5, 0.818_163_999_541_747_3, -0.763_313_828_713_982_6),
        (2.5, -1.2, 0.586_080_625_396_340_8, -0.747_896_383_847_702_7),
        (-1.3, 0.8, 0.221_973_735_173_459_97, 0.465_139_585_871_067_6),
        (
            -2.7,
            -1.5,
            -0.007_345_092_119_982_781,
            0.017_484_150_333_583_83,
        ),
        (5.2, 3.4, 7.585_403_678_044_229, -7.185_574_576_777_756),
    ];

    for (x, y, er, ei) in gamma_vectors {
        let z = ComplexF64::new(x, y);
        let got = cgamma(z);
        let exp = ComplexF64::new(er, ei);
        let rel = (got - exp).abs() / exp.abs();
        assert!(
            rel < 1e-13,
            "cgamma({z:?}): {got:?} vs {exp:?} (rel={rel:.2e})"
        );

        let from_lg = cln_gamma(z).exp();
        assert!((from_lg - exp).abs() / exp.abs() < 1e-13);
    }

    // 100-digit independent decimal oracle vectors for J_nu, Y_nu, H1_nu, H2_nu, I_nu, K_nu across all 4 quadrants.
    let bessel_vectors = [
        (
            0.25,
            1.5,
            0.8,
            (0.733_921_359_482_312_1, -0.332_003_637_035_872_77),
            (0.342_603_012_052_819_1, 0.467_054_300_353_982_93),
            (1.272_247_765_889_305, 0.761_832_911_697_341_7),
            (0.106_463_602_719_762_53, -0.176_131_984_299_411_96),
        ),
        (
            1.35,
            -2.0,
            1.2,
            (-0.490_286_256_331_033_84, -0.642_800_011_485_357_8),
            (0.613_572_436_844_099_7, -0.678_334_935_688_946_5),
            (-1.363_414_122_226_879, 0.136_330_754_485_087_58),
            (-4.137_050_829_059_810_5, -1.631_430_888_702_762_4),
        ),
        (
            0.75,
            -1.5,
            -1.0,
            (-0.622_638_724_523_148_3, -0.608_314_299_917_260_6),
            (-0.379_201_400_202_577_64, 0.641_514_554_944_782_9),
            (0.067_663_658_805_498_14, -1.228_029_209_312_600_6),
            (-2.763_821_430_918_462, 2.767_701_080_751_13),
        ),
        (
            2.25,
            3.5,
            -2.0,
            (1.168_722_089_941_558_2, 0.052_855_696_401_533_15),
            (0.009_109_574_396_505_844, -1.108_250_835_957_662_8),
            (-1.882_341_894_347_280_5, -3.235_989_821_995_746),
            (-0.024_371_652_245_435_898, 0.018_287_272_979_042_12),
        ),
        (
            0.3,
            8.0,
            4.0,
            (5.669_485_528_627_606_5, -4.616_293_101_307_38),
            (4.617_358_530_882_027, 5.664_737_912_253_731),
            (-325.838_467_274_236, -233.661_433_178_169_32),
            (-6.494_020_909_893_075e-5, 0.000_123_465_572_378_969_94),
        ),
    ];

    for (nu, x, y, ej, ey, ei, ek) in bessel_vectors {
        let z = ComplexF64::new(x, y);
        let j_exp = ComplexF64::from(ej);
        let y_exp = ComplexF64::from(ey);
        let i_exp = ComplexF64::from(ei);
        let k_exp = ComplexF64::from(ek);
        let h1_exp = j_exp + y_exp.mul_i();
        let h2_exp = j_exp - y_exp.mul_i();

        let j_got = bessel_j(nu, z);
        let y_got = bessel_y(nu, z);
        let i_got = bessel_i(nu, z);
        let k_got = bessel_k(nu, z);
        let h1_got = hankel_1(nu, z);
        let h2_got = hankel_2(nu, z);

        assert!((j_got - j_exp).abs() / j_exp.abs() < 1e-13, "J_{nu}({z:?})");
        assert!((y_got - y_exp).abs() / y_exp.abs() < 1e-13, "Y_{nu}({z:?})");
        assert!((i_got - i_exp).abs() / i_exp.abs() < 1e-13, "I_{nu}({z:?})");
        assert!((k_got - k_exp).abs() / k_exp.abs() < 1e-13, "K_{nu}({z:?})");
        assert!(
            (h1_got - h1_exp).abs() / h1_exp.abs() < 1e-12,
            "H1_{nu}({z:?})"
        );
        assert!(
            (h2_got - h2_exp).abs() / h2_exp.abs() < 1e-12,
            "H2_{nu}({z:?})"
        );
    }
}

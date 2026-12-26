//! `aarch64` ARM NEON vectorized elementary math backend (`2 × f64`, `4 × f32`).
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::aarch64::*;

#[derive(Clone, Copy)]
struct NeonF64(float64x2_t);

impl NeonF64 {
    const LANES: usize = 2;

    #[inline(always)]
    fn splat(v: f64) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vdupq_n_f64(v)) }
    }

    #[inline(always)]
    fn load_chunk(c: &[f64; 2]) -> Self {
        // SAFETY: `c` holds 2 `f64` elements for one unaligned NEON load.
        unsafe { Self(vld1q_f64(c.as_ptr())) }
    }

    #[inline(always)]
    fn store_chunk(self, c: &mut [f64; 2]) {
        // SAFETY: `c` holds 2 `f64` elements for one unaligned NEON store.
        unsafe { vst1q_f64(c.as_mut_ptr(), self.0) }
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vaddq_f64(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vsubq_f64(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vmulq_f64(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vdivq_f64(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn fmadd(self, b: Self, c: Self) -> Self {
        // SAFETY: NEON `vfmaq_f64(acc, a, b)` computes `acc + a * b` with single rounding.
        unsafe { Self(vfmaq_f64(c.0, self.0, b.0)) }
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vsqrtq_f64(self.0)) }
    }

    #[inline(always)]
    fn neg(self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vnegq_f64(self.0)) }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vabsq_f64(self.0)) }
    }

    #[inline(always)]
    fn copysign(self, sign: Self) -> Self {
        // SAFETY: Bitwise select of bit 63 from `sign` and bits 0..62 from `self`.
        unsafe { Self(vbslq_f64(vdupq_n_u64(1_u64 << 63), sign.0, self.0)) }
    }

    #[inline(always)]
    fn round_nearest(self) -> Self {
        // SAFETY: NEON round-to-nearest-even instruction.
        unsafe { Self(vrndnq_f64(self.0)) }
    }

    #[inline(always)]
    fn exp2_int(k: Self) -> Self {
        // SAFETY: For integer `k ∈ [-1021, 1021]`, `(k + 2^52 + 1023) << 52` constructs exact `2^k`.
        unsafe {
            let shifted = vaddq_f64(k.0, vdupq_n_f64(4_503_599_627_371_519.0));
            let bits = vshlq_n_u64::<52>(vreinterpretq_u64_f64(shifted));

            Self(vreinterpretq_f64_u64(bits))
        }
    }

    #[inline(always)]
    fn frexp_sqrt2(self) -> (Self, Self) {
        // SAFETY: NEON bitwise IEEE-754 exponent and mantissa decomposition.
        unsafe {
            let bits = vreinterpretq_u64_f64(self.0);
            let e_bits = vorrq_u64(vshrq_n_u64::<52>(bits), vdupq_n_u64(0x4330_0000_0000_0000));
            let mut ef = vsubq_f64(
                vreinterpretq_f64_u64(e_bits),
                vdupq_n_f64(4_503_599_627_371_519.0),
            );
            let m_bits = vorrq_u64(
                vandq_u64(bits, vdupq_n_u64(0x000f_ffff_ffff_ffff)),
                vdupq_n_u64(0x3ff0_0000_0000_0000),
            );
            let mut m = vreinterpretq_f64_u64(m_bits);
            let gt = vcgtq_f64(m, vdupq_n_f64(core::f64::consts::SQRT_2));

            m = vbslq_f64(gt, vmulq_f64(m, vdupq_n_f64(0.5)), m);
            ef = vbslq_f64(gt, vaddq_f64(ef, vdupq_n_f64(1.0)), ef);

            (Self(ef), Self(m))
        }
    }

    #[inline(always)]
    fn sin_cos_quadrant(k: Self, s: Self, c: Self) -> (Self, Self) {
        // SAFETY: Extract `q = k mod 4` from `k + 1.5 * 2^52` and apply swap/sign flips.
        unsafe {
            let q = vandq_u64(
                vreinterpretq_u64_f64(vaddq_f64(k.0, vdupq_n_f64(6_755_399_441_055_744.0))),
                vdupq_n_u64(3),
            );
            let swap = vtstq_u64(q, vdupq_n_u64(1));
            let sin_base = vbslq_f64(swap, c.0, s.0);
            let cos_base = vbslq_f64(swap, s.0, c.0);
            let sin_sign = vshlq_n_u64::<62>(vandq_u64(q, vdupq_n_u64(2)));
            let cos_sign =
                vshlq_n_u64::<62>(vandq_u64(vaddq_u64(q, vdupq_n_u64(1)), vdupq_n_u64(2)));

            (
                Self(vreinterpretq_f64_u64(veorq_u64(
                    vreinterpretq_u64_f64(sin_base),
                    sin_sign,
                ))),
                Self(vreinterpretq_f64_u64(veorq_u64(
                    vreinterpretq_u64_f64(cos_base),
                    cos_sign,
                ))),
            )
        }
    }

    #[inline(always)]
    fn cmplt(self, rhs: Self) -> uint64x2_t {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vcltq_f64(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmple(self, rhs: Self) -> uint64x2_t {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vcleq_f64(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmpgt(self, rhs: Self) -> uint64x2_t {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vcgtq_f64(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmpge(self, rhs: Self) -> uint64x2_t {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vcgeq_f64(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmpeq(self, rhs: Self) -> uint64x2_t {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vceqq_f64(self.0, rhs.0) }
    }

    #[inline(always)]
    fn mask_and(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vandq_u64(a, b) }
    }

    #[inline(always)]
    fn mask_all_true(m: uint64x2_t) -> bool {
        // SAFETY: Single horizontal UMINV checks all four 32-bit lanes are all-ones.
        unsafe { vminvq_u32(vreinterpretq_u32_u64(m)) == u32::MAX }
    }

    #[inline(always)]
    fn select(m: uint64x2_t, if_true: Self, if_false: Self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vbslq_f64(m, if_true.0, if_false.0)) }
    }
}

#[derive(Clone, Copy)]
struct NeonF32(float32x4_t);

impl NeonF32 {
    const LANES: usize = 4;

    #[inline(always)]
    fn splat(v: f32) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vdupq_n_f32(v)) }
    }

    #[inline(always)]
    fn load_chunk(c: &[f32; 4]) -> Self {
        // SAFETY: `c` holds 4 `f32` elements for one unaligned NEON load.
        unsafe { Self(vld1q_f32(c.as_ptr())) }
    }

    #[inline(always)]
    fn store_chunk(self, c: &mut [f32; 4]) {
        // SAFETY: `c` holds 4 `f32` elements for one unaligned NEON store.
        unsafe { vst1q_f32(c.as_mut_ptr(), self.0) }
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vaddq_f32(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vsubq_f32(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vmulq_f32(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vdivq_f32(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn fmadd(self, b: Self, c: Self) -> Self {
        // SAFETY: NEON `vfmaq_f32(acc, a, b)` computes `acc + a * b` with single rounding.
        unsafe { Self(vfmaq_f32(c.0, self.0, b.0)) }
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vsqrtq_f32(self.0)) }
    }

    #[inline(always)]
    fn neg(self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vnegq_f32(self.0)) }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vabsq_f32(self.0)) }
    }

    #[inline(always)]
    fn copysign(self, sign: Self) -> Self {
        // SAFETY: Bitwise select of bit 31 from `sign` and bits 0..30 from `self`.
        unsafe { Self(vbslq_f32(vdupq_n_u32(1_u32 << 31), sign.0, self.0)) }
    }

    #[inline(always)]
    fn round_nearest(self) -> Self {
        // SAFETY: NEON round-to-nearest-even instruction.
        unsafe { Self(vrndnq_f32(self.0)) }
    }

    #[inline(always)]
    fn exp2_int(k: Self) -> Self {
        // SAFETY: For integer `k ∈ [-126, 126]`, `(k + 2^23 + 127) << 23` constructs exact `2^k`.
        unsafe {
            let shifted = vaddq_f32(k.0, vdupq_n_f32(8_388_735.0));
            let bits = vshlq_n_u32::<23>(vreinterpretq_u32_f32(shifted));

            Self(vreinterpretq_f32_u32(bits))
        }
    }

    #[inline(always)]
    fn frexp_sqrt2(self) -> (Self, Self) {
        // SAFETY: NEON bitwise IEEE-754 exponent and mantissa decomposition.
        unsafe {
            let bits = vreinterpretq_u32_f32(self.0);
            let e_bits = vorrq_u32(vshrq_n_u32::<23>(bits), vdupq_n_u32(0x4b00_0000));
            let mut ef = vsubq_f32(vreinterpretq_f32_u32(e_bits), vdupq_n_f32(8_388_735.0));
            let m_bits = vorrq_u32(
                vandq_u32(bits, vdupq_n_u32(0x007f_ffff)),
                vdupq_n_u32(0x3f80_0000),
            );
            let mut m = vreinterpretq_f32_u32(m_bits);
            let gt = vcgtq_f32(m, vdupq_n_f32(core::f32::consts::SQRT_2));

            m = vbslq_f32(gt, vmulq_f32(m, vdupq_n_f32(0.5)), m);
            ef = vbslq_f32(gt, vaddq_f32(ef, vdupq_n_f32(1.0)), ef);

            (Self(ef), Self(m))
        }
    }

    #[inline(always)]
    fn sin_cos_quadrant(k: Self, s: Self, c: Self) -> (Self, Self) {
        // SAFETY: Extract `q = k mod 4` from `k + 1.5 * 2^23` and apply swap/sign flips.
        unsafe {
            let q = vandq_u32(
                vreinterpretq_u32_f32(vaddq_f32(k.0, vdupq_n_f32(12_582_912.0))),
                vdupq_n_u32(3),
            );
            let swap = vtstq_u32(q, vdupq_n_u32(1));
            let sin_base = vbslq_f32(swap, c.0, s.0);
            let cos_base = vbslq_f32(swap, s.0, c.0);
            let sin_sign = vshlq_n_u32::<30>(vandq_u32(q, vdupq_n_u32(2)));
            let cos_sign =
                vshlq_n_u32::<30>(vandq_u32(vaddq_u32(q, vdupq_n_u32(1)), vdupq_n_u32(2)));

            (
                Self(vreinterpretq_f32_u32(veorq_u32(
                    vreinterpretq_u32_f32(sin_base),
                    sin_sign,
                ))),
                Self(vreinterpretq_f32_u32(veorq_u32(
                    vreinterpretq_u32_f32(cos_base),
                    cos_sign,
                ))),
            )
        }
    }

    #[inline(always)]
    fn cmplt(self, rhs: Self) -> uint32x4_t {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vcltq_f32(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmple(self, rhs: Self) -> uint32x4_t {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vcleq_f32(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmpgt(self, rhs: Self) -> uint32x4_t {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vcgtq_f32(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmpge(self, rhs: Self) -> uint32x4_t {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vcgeq_f32(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmpeq(self, rhs: Self) -> uint32x4_t {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vceqq_f32(self.0, rhs.0) }
    }

    #[inline(always)]
    fn mask_and(a: uint32x4_t, b: uint32x4_t) -> uint32x4_t {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vandq_u32(a, b) }
    }

    #[inline(always)]
    fn mask_all_true(m: uint32x4_t) -> bool {
        // SAFETY: Single horizontal UMINV checks all four 32-bit lanes are all-ones.
        unsafe { vminvq_u32(m) == u32::MAX }
    }

    #[inline(always)]
    fn select(m: uint32x4_t, if_true: Self, if_false: Self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vbslq_f32(m, if_true.0, if_false.0)) }
    }
}

impl_elem_f64_kernels!(NeonF64, pub(super));
impl_elem_f32_kernels!(NeonF32, pub(super));

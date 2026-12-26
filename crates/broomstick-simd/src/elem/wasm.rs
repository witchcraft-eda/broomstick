//! `wasm32` `simd128` vectorized elementary math backend (`2 × f64`, `4 × f32`).
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::wasm32::*;

#[derive(Clone, Copy)]
struct WasmF64(v128);

impl WasmF64 {
    const LANES: usize = 2;

    #[inline(always)]
    fn splat(v: f64) -> Self {
        Self(f64x2_splat(v))
    }

    #[inline(always)]
    fn load_chunk(c: &[f64; 2]) -> Self {
        // SAFETY: `c` holds 2 `f64` elements for one unaligned 128-bit load.
        unsafe { Self(v128_load(c.as_ptr().cast::<v128>())) }
    }

    #[inline(always)]
    fn store_chunk(self, c: &mut [f64; 2]) {
        // SAFETY: `c` holds 2 `f64` elements for one unaligned 128-bit store.
        unsafe { v128_store(c.as_mut_ptr().cast::<v128>(), self.0) }
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(f64x2_add(self.0, rhs.0))
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(f64x2_sub(self.0, rhs.0))
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self(f64x2_mul(self.0, rhs.0))
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        Self(f64x2_div(self.0, rhs.0))
    }

    #[inline(always)]
    fn fmadd(self, b: Self, c: Self) -> Self {
        // WASM simd128 has no FMA; algorithms are verified <= 1 ULP without FMA.
        Self(f64x2_add(f64x2_mul(self.0, b.0), c.0))
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        Self(f64x2_sqrt(self.0))
    }

    #[inline(always)]
    fn neg(self) -> Self {
        Self(f64x2_neg(self.0))
    }

    #[inline(always)]
    fn abs(self) -> Self {
        Self(f64x2_abs(self.0))
    }

    #[inline(always)]
    fn copysign(self, sign: Self) -> Self {
        Self(v128_bitselect(sign.0, self.0, u64x2_splat(1_u64 << 63)))
    }

    #[inline(always)]
    fn round_nearest(self) -> Self {
        Self(f64x2_nearest(self.0))
    }

    #[inline(always)]
    fn exp2_int(k: Self) -> Self {
        let shifted = f64x2_add(k.0, f64x2_splat(4_503_599_627_371_519.0));
        Self(i64x2_shl(shifted, 52))
    }

    #[inline(always)]
    fn frexp_sqrt2(self) -> (Self, Self) {
        let e_bits = v128_or(u64x2_shr(self.0, 52), u64x2_splat(0x4330_0000_0000_0000));
        let mut ef = f64x2_sub(e_bits, f64x2_splat(4_503_599_627_371_519.0));
        let mut m = v128_or(
            v128_and(self.0, u64x2_splat(0x000f_ffff_ffff_ffff)),
            u64x2_splat(0x3ff0_0000_0000_0000),
        );
        let gt = f64x2_gt(m, f64x2_splat(core::f64::consts::SQRT_2));

        m = v128_bitselect(f64x2_mul(m, f64x2_splat(0.5)), m, gt);
        ef = v128_bitselect(f64x2_add(ef, f64x2_splat(1.0)), ef, gt);

        (Self(ef), Self(m))
    }

    #[inline(always)]
    fn sin_cos_quadrant(k: Self, s: Self, c: Self) -> (Self, Self) {
        let q = v128_and(
            f64x2_add(k.0, f64x2_splat(6_755_399_441_055_744.0)),
            u64x2_splat(3),
        );
        let swap = i64x2_eq(v128_and(q, u64x2_splat(1)), u64x2_splat(1));
        let sin_base = v128_bitselect(c.0, s.0, swap);
        let cos_base = v128_bitselect(s.0, c.0, swap);
        let sin_sign = i64x2_shl(v128_and(q, u64x2_splat(2)), 62);
        let cos_sign = i64x2_shl(v128_and(i64x2_add(q, u64x2_splat(1)), u64x2_splat(2)), 62);

        (
            Self(v128_xor(sin_base, sin_sign)),
            Self(v128_xor(cos_base, cos_sign)),
        )
    }

    #[inline(always)]
    fn cmplt(self, rhs: Self) -> v128 {
        f64x2_lt(self.0, rhs.0)
    }

    #[inline(always)]
    fn cmple(self, rhs: Self) -> v128 {
        f64x2_le(self.0, rhs.0)
    }

    #[inline(always)]
    fn cmpgt(self, rhs: Self) -> v128 {
        f64x2_gt(self.0, rhs.0)
    }

    #[inline(always)]
    fn cmpge(self, rhs: Self) -> v128 {
        f64x2_ge(self.0, rhs.0)
    }

    #[inline(always)]
    fn cmpeq(self, rhs: Self) -> v128 {
        f64x2_eq(self.0, rhs.0)
    }

    #[inline(always)]
    fn mask_and(a: v128, b: v128) -> v128 {
        v128_and(a, b)
    }

    #[inline(always)]
    fn mask_all_true(m: v128) -> bool {
        i64x2_all_true(m)
    }

    #[inline(always)]
    fn select(m: v128, if_true: Self, if_false: Self) -> Self {
        Self(v128_bitselect(if_true.0, if_false.0, m))
    }
}

#[derive(Clone, Copy)]
struct WasmF32(v128);

impl WasmF32 {
    const LANES: usize = 4;

    #[inline(always)]
    fn splat(v: f32) -> Self {
        Self(f32x4_splat(v))
    }

    #[inline(always)]
    fn load_chunk(c: &[f32; 4]) -> Self {
        // SAFETY: `c` holds 4 `f32` elements for one unaligned 128-bit load.
        unsafe { Self(v128_load(c.as_ptr().cast::<v128>())) }
    }

    #[inline(always)]
    fn store_chunk(self, c: &mut [f32; 4]) {
        // SAFETY: `c` holds 4 `f32` elements for one unaligned 128-bit store.
        unsafe { v128_store(c.as_mut_ptr().cast::<v128>(), self.0) }
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(f32x4_add(self.0, rhs.0))
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(f32x4_sub(self.0, rhs.0))
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self(f32x4_mul(self.0, rhs.0))
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        Self(f32x4_div(self.0, rhs.0))
    }

    #[inline(always)]
    fn fmadd(self, b: Self, c: Self) -> Self {
        Self(f32x4_add(f32x4_mul(self.0, b.0), c.0))
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        Self(f32x4_sqrt(self.0))
    }

    #[inline(always)]
    fn neg(self) -> Self {
        Self(f32x4_neg(self.0))
    }

    #[inline(always)]
    fn abs(self) -> Self {
        Self(f32x4_abs(self.0))
    }

    #[inline(always)]
    fn copysign(self, sign: Self) -> Self {
        Self(v128_bitselect(sign.0, self.0, u32x4_splat(1_u32 << 31)))
    }

    #[inline(always)]
    fn round_nearest(self) -> Self {
        Self(f32x4_nearest(self.0))
    }

    #[inline(always)]
    fn exp2_int(k: Self) -> Self {
        let shifted = f32x4_add(k.0, f32x4_splat(8_388_735.0));
        Self(i32x4_shl(shifted, 23))
    }

    #[inline(always)]
    fn frexp_sqrt2(self) -> (Self, Self) {
        let e_bits = v128_or(u32x4_shr(self.0, 23), u32x4_splat(0x4b00_0000));
        let mut ef = f32x4_sub(e_bits, f32x4_splat(8_388_735.0));
        let mut m = v128_or(
            v128_and(self.0, u32x4_splat(0x007f_ffff)),
            u32x4_splat(0x3f80_0000),
        );
        let gt = f32x4_gt(m, f32x4_splat(core::f32::consts::SQRT_2));

        m = v128_bitselect(f32x4_mul(m, f32x4_splat(0.5)), m, gt);
        ef = v128_bitselect(f32x4_add(ef, f32x4_splat(1.0)), ef, gt);

        (Self(ef), Self(m))
    }

    #[inline(always)]
    fn sin_cos_quadrant(k: Self, s: Self, c: Self) -> (Self, Self) {
        let q = v128_and(f32x4_add(k.0, f32x4_splat(12_582_912.0)), u32x4_splat(3));
        let swap = i32x4_eq(v128_and(q, u32x4_splat(1)), u32x4_splat(1));
        let sin_base = v128_bitselect(c.0, s.0, swap);
        let cos_base = v128_bitselect(s.0, c.0, swap);
        let sin_sign = i32x4_shl(v128_and(q, u32x4_splat(2)), 30);
        let cos_sign = i32x4_shl(v128_and(i32x4_add(q, u32x4_splat(1)), u32x4_splat(2)), 30);

        (
            Self(v128_xor(sin_base, sin_sign)),
            Self(v128_xor(cos_base, cos_sign)),
        )
    }

    #[inline(always)]
    fn cmplt(self, rhs: Self) -> v128 {
        f32x4_lt(self.0, rhs.0)
    }

    #[inline(always)]
    fn cmple(self, rhs: Self) -> v128 {
        f32x4_le(self.0, rhs.0)
    }

    #[inline(always)]
    fn cmpgt(self, rhs: Self) -> v128 {
        f32x4_gt(self.0, rhs.0)
    }

    #[inline(always)]
    fn cmpge(self, rhs: Self) -> v128 {
        f32x4_ge(self.0, rhs.0)
    }

    #[inline(always)]
    fn cmpeq(self, rhs: Self) -> v128 {
        f32x4_eq(self.0, rhs.0)
    }

    #[inline(always)]
    fn mask_and(a: v128, b: v128) -> v128 {
        v128_and(a, b)
    }

    #[inline(always)]
    fn mask_all_true(m: v128) -> bool {
        i32x4_all_true(m)
    }

    #[inline(always)]
    fn select(m: v128, if_true: Self, if_false: Self) -> Self {
        Self(v128_bitselect(if_true.0, if_false.0, m))
    }
}

impl_elem_f64_kernels!(WasmF64, pub(super));
impl_elem_f32_kernels!(WasmF32, pub(super));

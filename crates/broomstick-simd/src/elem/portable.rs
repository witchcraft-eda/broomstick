//! Pure-Rust portable elementary math backend (`#![forbid(unsafe_code)]`).
#![forbid(unsafe_code)]
#![allow(dead_code)]

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Arithmetic as _;
use broomstick_core::Elementary;

#[derive(Clone, Copy)]
struct ScalarF64(f64);

impl ScalarF64 {
    const LANES: usize = 1;

    #[inline(always)]
    fn splat(v: f64) -> Self {
        Self(v)
    }

    #[inline(always)]
    fn load_chunk(c: &[f64; 1]) -> Self {
        Self(c[0])
    }

    #[inline(always)]
    fn store_chunk(self, c: &mut [f64; 1]) {
        c[0] = self.0;
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0)
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self(self.0 * rhs.0)
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        Self(self.0 / rhs.0)
    }

    #[inline(always)]
    fn fmadd(self, b: Self, c: Self) -> Self {
        Self(self.0.mul_add(b.0, c.0))
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        Self(Elementary::sqrt(self.0))
    }

    #[inline(always)]
    fn neg(self) -> Self {
        Self(-self.0)
    }

    #[inline(always)]
    fn abs(self) -> Self {
        Self(f64::from_bits(self.0.to_bits() & !(1_u64 << 63)))
    }

    #[inline(always)]
    fn copysign(self, sign: Self) -> Self {
        Self(self.0.copysign(sign.0))
    }

    #[inline(always)]
    fn round_nearest(self) -> Self {
        #[cfg(feature = "std")]
        {
            Self(self.0.round_ties_even())
        }

        #[cfg(not(feature = "std"))]
        {
            const MAGIC: f64 = 6_755_399_441_055_744.0;

            if self.0.abs() >= 4_503_599_627_370_496.0 {
                self
            } else {
                Self(((self.0 + MAGIC) - MAGIC).copysign(self.0))
            }
        }
    }

    #[inline(always)]
    fn exp2_int(k: Self) -> Self {
        let bits = (k.0 + 4_503_599_627_371_519.0).to_bits() << 52;
        Self(f64::from_bits(bits))
    }

    #[inline(always)]
    fn frexp_sqrt2(self) -> (Self, Self) {
        let bits = self.0.to_bits();
        let e_bits = (bits >> 52) | 0x4330_0000_0000_0000;
        let mut ef = f64::from_bits(e_bits) - 4_503_599_627_371_519.0;
        let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);

        if m > core::f64::consts::SQRT_2 {
            m *= 0.5;
            ef += 1.0;
        }

        (Self(ef), Self(m))
    }

    #[inline(always)]
    fn sin_cos_quadrant(k: Self, s: Self, c: Self) -> (Self, Self) {
        let q = (k.0 + 6_755_399_441_055_744.0).to_bits() & 3;
        let (sin_base, cos_base) = if (q & 1) != 0 { (c.0, s.0) } else { (s.0, c.0) };
        let sin_sign = (q & 2) << 62;
        let cos_sign = ((q + 1) & 2) << 62;

        (
            Self(f64::from_bits(sin_base.to_bits() ^ sin_sign)),
            Self(f64::from_bits(cos_base.to_bits() ^ cos_sign)),
        )
    }

    #[inline(always)]
    fn cmplt(self, rhs: Self) -> bool {
        self.0 < rhs.0
    }

    #[inline(always)]
    fn cmple(self, rhs: Self) -> bool {
        self.0 <= rhs.0
    }

    #[inline(always)]
    fn cmpgt(self, rhs: Self) -> bool {
        self.0 > rhs.0
    }

    #[inline(always)]
    fn cmpge(self, rhs: Self) -> bool {
        self.0 >= rhs.0
    }

    #[inline(always)]
    fn cmpeq(self, rhs: Self) -> bool {
        self.0 == rhs.0
    }

    #[inline(always)]
    fn mask_and(a: bool, b: bool) -> bool {
        a & b
    }

    #[inline(always)]
    fn mask_all_true(m: bool) -> bool {
        m
    }

    #[inline(always)]
    fn select(m: bool, if_true: Self, if_false: Self) -> Self {
        if m { if_true } else { if_false }
    }
}

#[derive(Clone, Copy)]
struct ScalarF32(f32);

impl ScalarF32 {
    const LANES: usize = 1;

    #[inline(always)]
    fn splat(v: f32) -> Self {
        Self(v)
    }

    #[inline(always)]
    fn load_chunk(c: &[f32; 1]) -> Self {
        Self(c[0])
    }

    #[inline(always)]
    fn store_chunk(self, c: &mut [f32; 1]) {
        c[0] = self.0;
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0)
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self(self.0 * rhs.0)
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        Self(self.0 / rhs.0)
    }

    #[inline(always)]
    fn fmadd(self, b: Self, c: Self) -> Self {
        Self(self.0.mul_add(b.0, c.0))
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        Self(Elementary::sqrt(self.0))
    }

    #[inline(always)]
    fn neg(self) -> Self {
        Self(-self.0)
    }

    #[inline(always)]
    fn abs(self) -> Self {
        Self(f32::from_bits(self.0.to_bits() & !(1_u32 << 31)))
    }

    #[inline(always)]
    fn copysign(self, sign: Self) -> Self {
        Self(self.0.copysign(sign.0))
    }

    #[inline(always)]
    fn round_nearest(self) -> Self {
        #[cfg(feature = "std")]
        {
            Self(self.0.round_ties_even())
        }

        #[cfg(not(feature = "std"))]
        {
            const MAGIC: f32 = 12_582_912.0; // 1.5 * 2^23

            if self.0.abs() >= 8_388_608.0 {
                self
            } else {
                Self(((self.0 + MAGIC) - MAGIC).copysign(self.0))
            }
        }
    }

    #[inline(always)]
    fn exp2_int(k: Self) -> Self {
        let bits = (k.0 + 8_388_735.0).to_bits() << 23;
        Self(f32::from_bits(bits))
    }

    #[inline(always)]
    fn frexp_sqrt2(self) -> (Self, Self) {
        let bits = self.0.to_bits();
        let e_bits = (bits >> 23) | 0x4b00_0000;
        let mut ef = f32::from_bits(e_bits) - 8_388_735.0;
        let mut m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);

        if m > core::f32::consts::SQRT_2 {
            m *= 0.5;
            ef += 1.0;
        }

        (Self(ef), Self(m))
    }

    #[inline(always)]
    fn sin_cos_quadrant(k: Self, s: Self, c: Self) -> (Self, Self) {
        let q = (k.0 + 12_582_912.0).to_bits() & 3;
        let (sin_base, cos_base) = if (q & 1) != 0 { (c.0, s.0) } else { (s.0, c.0) };
        let sin_sign = (q & 2) << 30;
        let cos_sign = ((q + 1) & 2) << 30;

        (
            Self(f32::from_bits(sin_base.to_bits() ^ sin_sign)),
            Self(f32::from_bits(cos_base.to_bits() ^ cos_sign)),
        )
    }

    #[inline(always)]
    fn cmplt(self, rhs: Self) -> bool {
        self.0 < rhs.0
    }

    #[inline(always)]
    fn cmple(self, rhs: Self) -> bool {
        self.0 <= rhs.0
    }

    #[inline(always)]
    fn cmpgt(self, rhs: Self) -> bool {
        self.0 > rhs.0
    }

    #[inline(always)]
    fn cmpge(self, rhs: Self) -> bool {
        self.0 >= rhs.0
    }

    #[inline(always)]
    fn cmpeq(self, rhs: Self) -> bool {
        self.0 == rhs.0
    }

    #[inline(always)]
    fn mask_and(a: bool, b: bool) -> bool {
        a & b
    }

    #[inline(always)]
    fn mask_all_true(m: bool) -> bool {
        m
    }

    #[inline(always)]
    fn select(m: bool, if_true: Self, if_false: Self) -> Self {
        if m { if_true } else { if_false }
    }
}

impl_elem_f64_kernels!(ScalarF64, pub(super));
impl_elem_f32_kernels!(ScalarF32, pub(super));

//! Pure-Rust portable lane vectors (`#![forbid(unsafe_code)]`) backing fallback targets
//! and cross-ISA bit-identical parity verification.
#![forbid(unsafe_code)]

use core::fmt;
use core::ops::{Add, BitAnd, BitOr, BitXor, Div, Mul, Neg, Not, Sub};

use broomstick_core::{BranchlessMask, BranchlessReal};

use crate::lanes::{FixedWidthSimd, SimdVector};
use crate::portable::{max_num_f32, max_num_f64, min_num_f32, min_num_f64};

macro_rules! impl_portable_mask {
    ($name:ident, $lanes:literal, $doc:expr) => {
        #[doc = $doc]
        #[derive(Clone, Copy, PartialEq, Eq)]
        pub struct $name(pub(crate) [bool; $lanes]);

        impl $name {
            /// Construct a lane mask from a boolean array.
            #[inline(always)]
            #[must_use]
            pub const fn from_array(lanes: [bool; $lanes]) -> Self {
                Self(lanes)
            }

            /// Extract lane booleans into a fixed-size array.
            #[inline(always)]
            #[must_use]
            pub const fn to_array(self) -> [bool; $lanes] {
                self.0
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_tuple(stringify!($name)).field(&self.0).finish()
            }
        }

        impl BitAnd for $name {
            type Output = Self;

            #[inline(always)]
            fn bitand(self, rhs: Self) -> Self {
                Self(core::array::from_fn(|i| self.0[i] & rhs.0[i]))
            }
        }

        impl BitOr for $name {
            type Output = Self;

            #[inline(always)]
            fn bitor(self, rhs: Self) -> Self {
                Self(core::array::from_fn(|i| self.0[i] | rhs.0[i]))
            }
        }

        impl BitXor for $name {
            type Output = Self;

            #[inline(always)]
            fn bitxor(self, rhs: Self) -> Self {
                Self(core::array::from_fn(|i| self.0[i] ^ rhs.0[i]))
            }
        }

        impl Not for $name {
            type Output = Self;

            #[inline(always)]
            fn not(self) -> Self {
                Self(core::array::from_fn(|i| !self.0[i]))
            }
        }

        impl BranchlessMask for $name {
            #[inline(always)]
            fn all(self) -> bool {
                let mut acc = true;

                for b in self.0 {
                    acc &= b;
                }

                acc
            }

            #[inline(always)]
            fn any(self) -> bool {
                let mut acc = false;

                for b in self.0 {
                    acc |= b;
                }

                acc
            }
        }
    };
}

#[inline(always)]
fn tree_sum_f64<const N: usize>(a: [f64; N]) -> f64 {
    match N {
        2 => a[0] + a[1],
        4 => (a[0] + a[1]) + (a[2] + a[3]),
        8 => ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7])),
        _ => {
            let mut acc = 0.0_f64;

            for v in a {
                acc += v;
            }

            acc
        }
    }
}

#[inline(always)]
fn tree_sum_f32<const N: usize>(a: [f32; N]) -> f32 {
    match N {
        4 => (a[0] + a[1]) + (a[2] + a[3]),
        8 => ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7])),
        16 => {
            let lo = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
            let hi = ((a[8] + a[9]) + (a[10] + a[11])) + ((a[12] + a[13]) + (a[14] + a[15]));

            lo + hi
        }
        _ => {
            let mut acc = 0.0_f32;

            for v in a {
                acc += v;
            }

            acc
        }
    }
}

macro_rules! impl_portable_f64 {
    ($vec:ident, $mask:ident, $lanes:literal, $doc_vec:expr, $doc_mask:expr) => {
        impl_portable_mask!($mask, $lanes, $doc_mask);

        #[doc = $doc_vec]
        #[derive(Clone, Copy, PartialEq)]
        pub struct $vec(pub(crate) [f64; $lanes]);

        impl $vec {
            /// Compile-time lane count.
            pub const LANES: usize = $lanes;

            /// Broadcast `value` across all lanes.
            #[inline(always)]
            #[must_use]
            pub const fn splat(value: f64) -> Self {
                Self([value; $lanes])
            }

            /// Construct from a fixed-size lane array.
            #[inline(always)]
            #[must_use]
            pub const fn from_array(array: [f64; $lanes]) -> Self {
                Self(array)
            }

            /// Extract lanes into a fixed-size array.
            #[inline(always)]
            #[must_use]
            pub const fn to_array(self) -> [f64; $lanes] {
                self.0
            }
        }

        impl Default for $vec {
            #[inline(always)]
            fn default() -> Self {
                Self::splat(0.0)
            }
        }

        impl fmt::Debug for $vec {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_tuple(stringify!($vec)).field(&self.0).finish()
            }
        }

        impl Add for $vec {
            type Output = Self;

            #[inline(always)]
            fn add(self, rhs: Self) -> Self {
                Self(core::array::from_fn(|i| self.0[i] + rhs.0[i]))
            }
        }

        impl Sub for $vec {
            type Output = Self;

            #[inline(always)]
            fn sub(self, rhs: Self) -> Self {
                Self(core::array::from_fn(|i| self.0[i] - rhs.0[i]))
            }
        }

        impl Mul for $vec {
            type Output = Self;

            #[inline(always)]
            fn mul(self, rhs: Self) -> Self {
                Self(core::array::from_fn(|i| self.0[i] * rhs.0[i]))
            }
        }

        impl Div for $vec {
            type Output = Self;

            #[inline(always)]
            fn div(self, rhs: Self) -> Self {
                Self(core::array::from_fn(|i| self.0[i] / rhs.0[i]))
            }
        }

        impl Neg for $vec {
            type Output = Self;

            #[inline(always)]
            fn neg(self) -> Self {
                Self(core::array::from_fn(|i| -self.0[i]))
            }
        }

        impl BranchlessReal for $vec {
            type Mask = $mask;

            #[inline(always)]
            fn constant_like(self, x: f64) -> Self {
                Self::splat(x)
            }

            #[inline(always)]
            fn mul_add(self, a: Self, b: Self) -> Self {
                Self(core::array::from_fn(|i| {
                    <f64 as BranchlessReal>::mul_add(self.0[i], a.0[i], b.0[i])
                }))
            }

            #[inline(always)]
            fn lt(self, rhs: Self) -> $mask {
                $mask(core::array::from_fn(|i| self.0[i] < rhs.0[i]))
            }

            #[inline(always)]
            fn le(self, rhs: Self) -> $mask {
                $mask(core::array::from_fn(|i| self.0[i] <= rhs.0[i]))
            }

            #[inline(always)]
            fn gt(self, rhs: Self) -> $mask {
                $mask(core::array::from_fn(|i| self.0[i] > rhs.0[i]))
            }

            #[inline(always)]
            fn ge(self, rhs: Self) -> $mask {
                $mask(core::array::from_fn(|i| self.0[i] >= rhs.0[i]))
            }

            #[inline(always)]
            fn select(mask: $mask, if_true: Self, if_false: Self) -> Self {
                Self(core::array::from_fn(|i| {
                    if mask.0[i] {
                        if_true.0[i]
                    } else {
                        if_false.0[i]
                    }
                }))
            }

            #[inline(always)]
            fn abs(self) -> Self {
                Self(core::array::from_fn(|i| {
                    <f64 as BranchlessReal>::abs(self.0[i])
                }))
            }

            #[inline(always)]
            fn min(self, rhs: Self) -> Self {
                Self(core::array::from_fn(|i| min_num_f64(self.0[i], rhs.0[i])))
            }

            #[inline(always)]
            fn max(self, rhs: Self) -> Self {
                Self(core::array::from_fn(|i| max_num_f64(self.0[i], rhs.0[i])))
            }

            #[inline(always)]
            fn sqrt(self) -> Self {
                Self(core::array::from_fn(|i| {
                    <f64 as BranchlessReal>::sqrt(self.0[i])
                }))
            }

            #[inline(always)]
            fn recip(self) -> Self {
                Self(core::array::from_fn(|i| 1.0 / self.0[i]))
            }

            #[inline]
            fn exp(self) -> Self {
                Self(core::array::from_fn(|i| {
                    <f64 as BranchlessReal>::exp(self.0[i])
                }))
            }

            #[inline]
            fn exp_m1(self) -> Self {
                Self(core::array::from_fn(|i| {
                    <f64 as BranchlessReal>::exp_m1(self.0[i])
                }))
            }

            #[inline]
            fn exp_expm1(self) -> (Self, Self) {
                let mut e = [0.0_f64; $lanes];
                let mut m = [0.0_f64; $lanes];

                for i in 0..$lanes {
                    let (ei, mi) = <f64 as BranchlessReal>::exp_expm1(self.0[i]);
                    e[i] = ei;
                    m[i] = mi;
                }

                (Self(e), Self(m))
            }

            #[inline]
            fn ln(self) -> Self {
                Self(core::array::from_fn(|i| {
                    <f64 as BranchlessReal>::ln(self.0[i])
                }))
            }

            #[inline]
            fn ln_1p(self) -> Self {
                Self(core::array::from_fn(|i| {
                    <f64 as BranchlessReal>::ln_1p(self.0[i])
                }))
            }

            #[inline]
            fn tanh(self) -> Self {
                Self(core::array::from_fn(|i| {
                    <f64 as BranchlessReal>::tanh(self.0[i])
                }))
            }

            #[inline]
            fn tanh_sech2(self) -> (Self, Self) {
                let mut t = [0.0_f64; $lanes];
                let mut s2 = [0.0_f64; $lanes];

                for i in 0..$lanes {
                    let (ti, s2i) = <f64 as BranchlessReal>::tanh_sech2(self.0[i]);
                    t[i] = ti;
                    s2[i] = s2i;
                }

                (Self(t), Self(s2))
            }

            #[inline]
            fn sin_cos(self) -> (Self, Self) {
                let mut s = [0.0_f64; $lanes];
                let mut c = [0.0_f64; $lanes];

                for i in 0..$lanes {
                    let (sv, cv) = <f64 as BranchlessReal>::sin_cos(self.0[i]);
                    s[i] = sv;
                    c[i] = cv;
                }

                (Self(s), Self(c))
            }

            #[inline]
            fn limexp(self, x_max: f64) -> Self {
                Self(core::array::from_fn(|i| {
                    <f64 as BranchlessReal>::limexp(self.0[i], x_max)
                }))
            }

            #[inline]
            fn limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
                let mut v = [0.0_f64; $lanes];
                let mut d = [0.0_f64; $lanes];

                for i in 0..$lanes {
                    let (vi, di) = <f64 as BranchlessReal>::limexp_with_deriv(self.0[i], x_max);
                    v[i] = vi;
                    d[i] = di;
                }

                (Self(v), Self(d))
            }

            #[inline]
            fn va_limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
                let mut v = [0.0_f64; $lanes];
                let mut d = [0.0_f64; $lanes];

                for i in 0..$lanes {
                    let (vi, di) = <f64 as BranchlessReal>::va_limexp_with_deriv(self.0[i], x_max);
                    v[i] = vi;
                    d[i] = di;
                }

                (Self(v), Self(d))
            }

            #[inline]
            fn softplus(self) -> Self {
                Self(core::array::from_fn(|i| {
                    <f64 as BranchlessReal>::softplus(self.0[i])
                }))
            }

            #[inline]
            fn sigmoid(self) -> Self {
                Self(core::array::from_fn(|i| {
                    <f64 as BranchlessReal>::sigmoid(self.0[i])
                }))
            }

            #[inline]
            fn softplus_sigmoid(self) -> (Self, Self) {
                let mut sp = [0.0_f64; $lanes];
                let mut sig = [0.0_f64; $lanes];

                for i in 0..$lanes {
                    let (spi, sigi) = <f64 as BranchlessReal>::softplus_sigmoid(self.0[i]);
                    sp[i] = spi;
                    sig[i] = sigi;
                }

                (Self(sp), Self(sig))
            }

            #[inline]
            fn smooth_abs(self, eps: f64) -> Self {
                Self(core::array::from_fn(|i| {
                    <f64 as BranchlessReal>::smooth_abs(self.0[i], eps)
                }))
            }

            #[inline]
            fn smooth_abs_vec(self, eps: Self) -> Self {
                Self(core::array::from_fn(|i| {
                    <f64 as BranchlessReal>::smooth_abs_vec(self.0[i], eps.0[i])
                }))
            }
        }

        impl FixedWidthSimd for $vec {
            const LANES: usize = $lanes;
            type Scalar = f64;
            type Array = [f64; $lanes];

            #[inline(always)]
            fn from_array(array: [f64; $lanes]) -> Self {
                Self(array)
            }

            #[inline(always)]
            fn to_array(self) -> [f64; $lanes] {
                self.0
            }
        }

        impl SimdVector for $vec {
            type Scalar = f64;

            #[inline(always)]
            fn lanes() -> usize {
                $lanes
            }

            #[inline(always)]
            fn splat(value: f64) -> Self {
                Self::splat(value)
            }

            #[inline(always)]
            fn load_unaligned(src: &[f64]) -> Self {
                assert!(
                    src.len() >= $lanes,
                    "load_unaligned requires at least {} elements, got {}",
                    $lanes,
                    src.len()
                );

                let mut arr = [0.0_f64; $lanes];
                arr.copy_from_slice(&src[..$lanes]);

                Self(arr)
            }

            #[inline(always)]
            fn store_unaligned(self, dst: &mut [f64]) {
                assert!(
                    dst.len() >= $lanes,
                    "store_unaligned requires at least {} elements, got {}",
                    $lanes,
                    dst.len()
                );

                dst[..$lanes].copy_from_slice(&self.0);
            }

            #[inline]
            fn load_masked(src: &[f64], active_lanes: usize, fill: f64) -> Self {
                let n = active_lanes.min($lanes).min(src.len());
                let mut arr = [fill; $lanes];
                arr[..n].copy_from_slice(&src[..n]);

                Self(arr)
            }

            #[inline]
            fn store_masked(self, dst: &mut [f64], active_lanes: usize) {
                let n = active_lanes.min($lanes).min(dst.len());
                dst[..n].copy_from_slice(&self.0[..n]);
            }

            #[inline]
            fn reduce_sum(self) -> f64 {
                tree_sum_f64(self.0)
            }

            #[inline]
            fn reduce_min(self) -> f64 {
                let mut acc = self.0[0];

                for i in 1..$lanes {
                    acc = min_num_f64(acc, self.0[i]);
                }

                acc
            }

            #[inline]
            fn reduce_max(self) -> f64 {
                let mut acc = self.0[0];

                for i in 1..$lanes {
                    acc = max_num_f64(acc, self.0[i]);
                }

                acc
            }
        }
    };
}

macro_rules! impl_portable_f32 {
    ($vec:ident, $mask:ident, $lanes:literal, $doc_vec:expr, $doc_mask:expr) => {
        impl_portable_mask!($mask, $lanes, $doc_mask);

        #[doc = $doc_vec]
        #[derive(Clone, Copy, PartialEq)]
        pub struct $vec(pub(crate) [f32; $lanes]);

        impl $vec {
            /// Compile-time lane count.
            pub const LANES: usize = $lanes;

            /// Broadcast `value` across all lanes.
            #[inline(always)]
            #[must_use]
            pub const fn splat(value: f32) -> Self {
                Self([value; $lanes])
            }

            /// Construct from a fixed-size lane array.
            #[inline(always)]
            #[must_use]
            pub const fn from_array(array: [f32; $lanes]) -> Self {
                Self(array)
            }

            /// Extract lanes into a fixed-size array.
            #[inline(always)]
            #[must_use]
            pub const fn to_array(self) -> [f32; $lanes] {
                self.0
            }
        }

        impl Default for $vec {
            #[inline(always)]
            fn default() -> Self {
                Self::splat(0.0)
            }
        }

        impl fmt::Debug for $vec {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_tuple(stringify!($vec)).field(&self.0).finish()
            }
        }

        impl Add for $vec {
            type Output = Self;

            #[inline(always)]
            fn add(self, rhs: Self) -> Self {
                Self(core::array::from_fn(|i| self.0[i] + rhs.0[i]))
            }
        }

        impl Sub for $vec {
            type Output = Self;

            #[inline(always)]
            fn sub(self, rhs: Self) -> Self {
                Self(core::array::from_fn(|i| self.0[i] - rhs.0[i]))
            }
        }

        impl Mul for $vec {
            type Output = Self;

            #[inline(always)]
            fn mul(self, rhs: Self) -> Self {
                Self(core::array::from_fn(|i| self.0[i] * rhs.0[i]))
            }
        }

        impl Div for $vec {
            type Output = Self;

            #[inline(always)]
            fn div(self, rhs: Self) -> Self {
                Self(core::array::from_fn(|i| self.0[i] / rhs.0[i]))
            }
        }

        impl Neg for $vec {
            type Output = Self;

            #[inline(always)]
            fn neg(self) -> Self {
                Self(core::array::from_fn(|i| -self.0[i]))
            }
        }

        impl BranchlessReal for $vec {
            type Mask = $mask;

            #[inline(always)]
            fn constant_like(self, x: f64) -> Self {
                Self::splat(x as f32)
            }

            #[inline(always)]
            fn mul_add(self, a: Self, b: Self) -> Self {
                Self(core::array::from_fn(|i| {
                    <f32 as BranchlessReal>::mul_add(self.0[i], a.0[i], b.0[i])
                }))
            }

            #[inline(always)]
            fn lt(self, rhs: Self) -> $mask {
                $mask(core::array::from_fn(|i| self.0[i] < rhs.0[i]))
            }

            #[inline(always)]
            fn le(self, rhs: Self) -> $mask {
                $mask(core::array::from_fn(|i| self.0[i] <= rhs.0[i]))
            }

            #[inline(always)]
            fn gt(self, rhs: Self) -> $mask {
                $mask(core::array::from_fn(|i| self.0[i] > rhs.0[i]))
            }

            #[inline(always)]
            fn ge(self, rhs: Self) -> $mask {
                $mask(core::array::from_fn(|i| self.0[i] >= rhs.0[i]))
            }

            #[inline(always)]
            fn select(mask: $mask, if_true: Self, if_false: Self) -> Self {
                Self(core::array::from_fn(|i| {
                    if mask.0[i] {
                        if_true.0[i]
                    } else {
                        if_false.0[i]
                    }
                }))
            }

            #[inline(always)]
            fn abs(self) -> Self {
                Self(core::array::from_fn(|i| {
                    <f32 as BranchlessReal>::abs(self.0[i])
                }))
            }

            #[inline(always)]
            fn min(self, rhs: Self) -> Self {
                Self(core::array::from_fn(|i| min_num_f32(self.0[i], rhs.0[i])))
            }

            #[inline(always)]
            fn max(self, rhs: Self) -> Self {
                Self(core::array::from_fn(|i| max_num_f32(self.0[i], rhs.0[i])))
            }

            #[inline(always)]
            fn sqrt(self) -> Self {
                Self(core::array::from_fn(|i| {
                    <f32 as BranchlessReal>::sqrt(self.0[i])
                }))
            }

            #[inline(always)]
            fn recip(self) -> Self {
                Self(core::array::from_fn(|i| 1.0_f32 / self.0[i]))
            }

            #[inline]
            fn exp(self) -> Self {
                Self(core::array::from_fn(|i| {
                    <f32 as BranchlessReal>::exp(self.0[i])
                }))
            }

            #[inline]
            fn exp_m1(self) -> Self {
                Self(core::array::from_fn(|i| {
                    <f32 as BranchlessReal>::exp_m1(self.0[i])
                }))
            }

            #[inline]
            fn exp_expm1(self) -> (Self, Self) {
                let mut e = [0.0_f32; $lanes];
                let mut m = [0.0_f32; $lanes];

                for i in 0..$lanes {
                    let (ei, mi) = <f32 as BranchlessReal>::exp_expm1(self.0[i]);
                    e[i] = ei;
                    m[i] = mi;
                }

                (Self(e), Self(m))
            }

            #[inline]
            fn ln(self) -> Self {
                Self(core::array::from_fn(|i| {
                    <f32 as BranchlessReal>::ln(self.0[i])
                }))
            }

            #[inline]
            fn ln_1p(self) -> Self {
                Self(core::array::from_fn(|i| {
                    <f32 as BranchlessReal>::ln_1p(self.0[i])
                }))
            }

            #[inline]
            fn tanh(self) -> Self {
                Self(core::array::from_fn(|i| {
                    <f32 as BranchlessReal>::tanh(self.0[i])
                }))
            }

            #[inline]
            fn tanh_sech2(self) -> (Self, Self) {
                let mut t = [0.0_f32; $lanes];
                let mut s2 = [0.0_f32; $lanes];

                for i in 0..$lanes {
                    let (ti, s2i) = <f32 as BranchlessReal>::tanh_sech2(self.0[i]);
                    t[i] = ti;
                    s2[i] = s2i;
                }

                (Self(t), Self(s2))
            }

            #[inline]
            fn sin_cos(self) -> (Self, Self) {
                let mut s = [0.0_f32; $lanes];
                let mut c = [0.0_f32; $lanes];

                for i in 0..$lanes {
                    let (sv, cv) = <f32 as BranchlessReal>::sin_cos(self.0[i]);
                    s[i] = sv;
                    c[i] = cv;
                }

                (Self(s), Self(c))
            }

            #[inline]
            fn limexp(self, x_max: f64) -> Self {
                Self(core::array::from_fn(|i| {
                    <f32 as BranchlessReal>::limexp(self.0[i], x_max)
                }))
            }

            #[inline]
            fn limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
                let mut v = [0.0_f32; $lanes];
                let mut d = [0.0_f32; $lanes];

                for i in 0..$lanes {
                    let (vi, di) = <f32 as BranchlessReal>::limexp_with_deriv(self.0[i], x_max);
                    v[i] = vi;
                    d[i] = di;
                }

                (Self(v), Self(d))
            }

            #[inline]
            fn va_limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
                let mut v = [0.0_f32; $lanes];
                let mut d = [0.0_f32; $lanes];

                for i in 0..$lanes {
                    let (vi, di) = <f32 as BranchlessReal>::va_limexp_with_deriv(self.0[i], x_max);
                    v[i] = vi;
                    d[i] = di;
                }

                (Self(v), Self(d))
            }

            #[inline]
            fn softplus(self) -> Self {
                Self(core::array::from_fn(|i| {
                    <f32 as BranchlessReal>::softplus(self.0[i])
                }))
            }

            #[inline]
            fn sigmoid(self) -> Self {
                Self(core::array::from_fn(|i| {
                    <f32 as BranchlessReal>::sigmoid(self.0[i])
                }))
            }

            #[inline]
            fn softplus_sigmoid(self) -> (Self, Self) {
                let mut sp = [0.0_f32; $lanes];
                let mut sig = [0.0_f32; $lanes];

                for i in 0..$lanes {
                    let (spi, sigi) = <f32 as BranchlessReal>::softplus_sigmoid(self.0[i]);
                    sp[i] = spi;
                    sig[i] = sigi;
                }

                (Self(sp), Self(sig))
            }

            #[inline]
            fn smooth_abs(self, eps: f64) -> Self {
                Self(core::array::from_fn(|i| {
                    <f32 as BranchlessReal>::smooth_abs(self.0[i], eps)
                }))
            }

            #[inline]
            fn smooth_abs_vec(self, eps: Self) -> Self {
                Self(core::array::from_fn(|i| {
                    <f32 as BranchlessReal>::smooth_abs_vec(self.0[i], eps.0[i])
                }))
            }
        }

        impl FixedWidthSimd for $vec {
            const LANES: usize = $lanes;
            type Scalar = f32;
            type Array = [f32; $lanes];

            #[inline(always)]
            fn from_array(array: [f32; $lanes]) -> Self {
                Self(array)
            }

            #[inline(always)]
            fn to_array(self) -> [f32; $lanes] {
                self.0
            }
        }

        impl SimdVector for $vec {
            type Scalar = f32;

            #[inline(always)]
            fn lanes() -> usize {
                $lanes
            }

            #[inline(always)]
            fn splat(value: f32) -> Self {
                Self::splat(value)
            }

            #[inline(always)]
            fn load_unaligned(src: &[f32]) -> Self {
                assert!(
                    src.len() >= $lanes,
                    "load_unaligned requires at least {} elements, got {}",
                    $lanes,
                    src.len()
                );

                let mut arr = [0.0_f32; $lanes];
                arr.copy_from_slice(&src[..$lanes]);

                Self(arr)
            }

            #[inline(always)]
            fn store_unaligned(self, dst: &mut [f32]) {
                assert!(
                    dst.len() >= $lanes,
                    "store_unaligned requires at least {} elements, got {}",
                    $lanes,
                    dst.len()
                );

                dst[..$lanes].copy_from_slice(&self.0);
            }

            #[inline]
            fn load_masked(src: &[f32], active_lanes: usize, fill: f32) -> Self {
                let n = active_lanes.min($lanes).min(src.len());
                let mut arr = [fill; $lanes];
                arr[..n].copy_from_slice(&src[..n]);

                Self(arr)
            }

            #[inline]
            fn store_masked(self, dst: &mut [f32], active_lanes: usize) {
                let n = active_lanes.min($lanes).min(dst.len());
                dst[..n].copy_from_slice(&self.0[..n]);
            }

            #[inline]
            fn reduce_sum(self) -> f32 {
                tree_sum_f32(self.0)
            }

            #[inline]
            fn reduce_min(self) -> f32 {
                let mut acc = self.0[0];

                for i in 1..$lanes {
                    acc = min_num_f32(acc, self.0[i]);
                }

                acc
            }

            #[inline]
            fn reduce_max(self) -> f32 {
                let mut acc = self.0[0];

                for i in 1..$lanes {
                    acc = max_num_f32(acc, self.0[i]);
                }

                acc
            }
        }
    };
}

impl_portable_f64!(
    PortableF64x2,
    PortableMask64x2,
    2,
    "Portable 2-lane `f64` vector (`[f64; 2]`).",
    "Portable 2-lane `f64` mask (`[bool; 2]`)."
);
impl_portable_f64!(
    PortableF64x4,
    PortableMask64x4,
    4,
    "Portable 4-lane `f64` vector (`[f64; 4]`).",
    "Portable 4-lane `f64` mask (`[bool; 4]`)."
);
impl_portable_f64!(
    PortableF64x8,
    PortableMask64x8,
    8,
    "Portable 8-lane `f64` vector (`[f64; 8]`).",
    "Portable 8-lane `f64` mask (`[bool; 8]`)."
);

impl_portable_f32!(
    PortableF32x4,
    PortableMask32x4,
    4,
    "Portable 4-lane `f32` vector (`[f32; 4]`).",
    "Portable 4-lane `f32` mask (`[bool; 4]`)."
);
impl_portable_f32!(
    PortableF32x8,
    PortableMask32x8,
    8,
    "Portable 8-lane `f32` vector (`[f32; 8]`).",
    "Portable 8-lane `f32` mask (`[bool; 8]`)."
);
impl_portable_f32!(
    PortableF32x16,
    PortableMask32x16,
    16,
    "Portable 16-lane `f32` vector (`[f32; 16]`).",
    "Portable 16-lane `f32` mask (`[bool; 16]`)."
);

impl PortableF64x4 {
    /// Construct a 4-lane `f64` vector from four scalar lanes.
    #[inline(always)]
    #[must_use]
    pub const fn new(a: f64, b: f64, c: f64, d: f64) -> Self {
        Self([a, b, c, d])
    }
}

impl PortableF64x8 {
    /// Combine two 4-lane `f64` halves into an 8-lane vector `[lo[0..4], hi[0..4]]`.
    #[inline(always)]
    #[must_use]
    pub const fn from_halves(lo: PortableF64x4, hi: PortableF64x4) -> Self {
        let l = lo.0;
        let h = hi.0;

        Self([l[0], l[1], l[2], l[3], h[0], h[1], h[2], h[3]])
    }

    /// Split an 8-lane `f64` vector into its low and high 4-lane halves.
    #[inline(always)]
    #[must_use]
    pub const fn split(self) -> (PortableF64x4, PortableF64x4) {
        let a = self.0;

        (
            PortableF64x4([a[0], a[1], a[2], a[3]]),
            PortableF64x4([a[4], a[5], a[6], a[7]]),
        )
    }
}

#![cfg_attr(not(feature = "std"), no_std)]
#![doc = include_str!("../README.md")]
#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

//! Transformations write directly to the destination and allocate no buffers.
//! Scaling and affine operations use `f64` intermediates for both input types.
//! Reductions use four lanes, so their rounding order can differ from a serial sum.
//!
//! Separate `aarch64` SVE/SVE2 + NEON, `x86_64` AVX-512F+DQ+VL / AVX-512F + AVX2+FMA, `wasm32`
//! `simd128`, and portable Rust backends keep this crate usable on stable Rust
//! while `std::simd` remains nightly-only
//! ([rust-lang/rust#86656](https://github.com/rust-lang/rust/issues/86656)).

#[cfg(all(test, not(feature = "std")))]
extern crate std;

use broomstick_core::Float;

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod neon;

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod sve;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
mod wasm;

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx512;

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod x86_64;

mod portable;

pub mod complex;
#[cfg(feature = "compress")]
pub mod compress;
pub mod elem;
pub mod half;
pub mod lanes;
pub mod scan;

pub use broomstick_sum::{BinnedAccumulator, acc_dot, acc_sum, acc_sum_f32, ozaki};

#[cfg(all(target_arch = "aarch64", not(miri)))]
use neon as backend;
#[cfg(any(
    miri,
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))
))]
use portable as backend;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
use wasm as backend;
#[cfg(all(target_arch = "x86_64", not(miri)))]
use x86_64 as backend;

// Positive infinity has all exponent bits set and zero sign and fraction bits.
const F64_EXP_MASK: u64 = f64::INFINITY.to_bits();
const F32_EXP_MASK: u32 = f32::INFINITY.to_bits();

// Exact power-of-two scaling bands for overflow/underflow-safe Euclidean norms.
// Multiplying by exact powers of two introduces zero rounding error.
const F64_HI_THRESH: f64 = f64::from_bits((1023 + 500) << 52);
const F64_LO_THRESH: f64 = f64::from_bits((1023 - 500) << 52);
const F64_HI_SCALE: f64 = f64::from_bits((1023 - 600) << 52);
const F64_HI_INV_SCALE: f64 = f64::from_bits((1023 + 600) << 52);
const F64_LO_SCALE: f64 = f64::from_bits((1023 + 600) << 52);
const F64_LO_INV_SCALE: f64 = f64::from_bits((1023 - 600) << 52);

const F32_HI_THRESH: f32 = f32::from_bits((127 + 50) << 23);
const F32_LO_THRESH: f32 = f32::from_bits((127 - 50) << 23);
const F32_HI_SCALE: f32 = f32::from_bits((127 - 72) << 23);
const F32_HI_INV_SCALE: f32 = f32::from_bits((127 + 72) << 23);
const F32_LO_SCALE: f32 = f32::from_bits((127 + 96) << 23);
const F32_LO_INV_SCALE: f32 = f32::from_bits((127 - 96) << 23);

trait Kernels: Sized {
    fn linear(src: &[Self], dst: &mut [Self], scale: f64, divide: bool);
    fn scale_assign(dst: &mut [Self], scale: f64);
    fn affine(src: &[Self], dst: &mut [Self], scale: f64, offset: f64, inverse: bool);
    fn add_slice(a: &[Self], b: &[Self], dst: &mut [Self]);
    fn sub_slice(a: &[Self], b: &[Self], dst: &mut [Self]);
    fn mul_slice(a: &[Self], b: &[Self], dst: &mut [Self]);
    fn div_slice(a: &[Self], b: &[Self], dst: &mut [Self]);
    fn neg_slice(src: &[Self], dst: &mut [Self]);
    fn min_slice(a: &[Self], b: &[Self], dst: &mut [Self]);
    fn max_slice(a: &[Self], b: &[Self], dst: &mut [Self]);
    fn add_assign_slice(dst: &mut [Self], rhs: &[Self]);
    fn sub_assign_slice(dst: &mut [Self], rhs: &[Self]);
    fn axpy(a: Self, x: &[Self], y: &mut [Self]);
    fn axpy_out(a: Self, x: &[Self], y: &[Self], dst: &mut [Self]);
    fn axpby(a: Self, x: &[Self], b: Self, y: &[Self], dst: &mut [Self]);
    fn fma(a: &[Self], b: &[Self], c: &[Self], dst: &mut [Self]);
    fn abs_slice(src: &[Self], dst: &mut [Self]);
    fn clamp_slice(src: &[Self], dst: &mut [Self], lo: Self, hi: Self);
    fn prefix_sum(src: &[Self], dst: &mut [Self]);
    fn finite(src: &[Self]) -> bool;
    fn extrema(src: &[Self]) -> Option<(Self, Self)>;
    fn max_abs_val(src: &[Self]) -> Option<Self>;
    fn sum(src: &[Self]) -> Self;
    fn sum_abs_val(src: &[Self]) -> Self;
    fn dot(a: &[Self], b: &[Self]) -> Self;
    fn dot2_val(a: &[Self], b: &[Self]) -> Self;
    fn l2_norm(src: &[Self]) -> Self;
}

/// Scalar supported by the four-lane kernels. Implemented for `f32` and `f64`.
#[expect(
    private_bounds,
    reason = "only checked entry points may invoke the kernels"
)]
pub trait SimdScalar: Kernels + scan::ScanKernels + Float {}

#[derive(Clone, Copy)]
enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
}

struct BinarySliceKernel<'a, S> {
    op: BinaryOp,
    a: &'a [S],
    b: &'a [S],
    dst: &'a mut [S],
}

impl<S: Float> lanes::SimdKernel<S> for BinarySliceKernel<'_, S> {
    type Output = ();

    #[inline]
    fn run<V: lanes::SimdVector<Scalar = S>>(self) {
        let width = V::lanes();
        let len = self.a.len();
        let mut pos = 0;

        let apply = |va: V, vb: V| match self.op {
            BinaryOp::Add => va + vb,
            BinaryOp::Sub => va - vb,
            BinaryOp::Mul => va * vb,
            BinaryOp::Div => va / vb,
            BinaryOp::Min => va.min(vb),
            BinaryOp::Max => va.max(vb),
        };

        while pos + 2 * width <= len {
            let a0 = V::load_unaligned(&self.a[pos..]);
            let b0 = V::load_unaligned(&self.b[pos..]);
            let a1 = V::load_unaligned(&self.a[pos + width..]);
            let b1 = V::load_unaligned(&self.b[pos + width..]);

            apply(a0, b0).store_unaligned(&mut self.dst[pos..]);
            apply(a1, b1).store_unaligned(&mut self.dst[pos + width..]);
            pos += 2 * width;
        }

        while pos + width <= len {
            let va = V::load_unaligned(&self.a[pos..]);
            let vb = V::load_unaligned(&self.b[pos..]);

            apply(va, vb).store_unaligned(&mut self.dst[pos..]);
            pos += width;
        }

        let rem = len - pos;

        if rem > 0 {
            let va = V::load_masked(&self.a[pos..], rem, S::ZERO);
            let vb = V::load_masked(&self.b[pos..], rem, S::ONE);

            apply(va, vb).store_masked(&mut self.dst[pos..], rem);
        }
    }
}

struct InPlaceBinaryKernel<'a, S> {
    sub: bool,
    dst: &'a mut [S],
    rhs: &'a [S],
}

impl<S: Float> lanes::SimdKernel<S> for InPlaceBinaryKernel<'_, S> {
    type Output = ();

    #[inline]
    fn run<V: lanes::SimdVector<Scalar = S>>(self) {
        let width = V::lanes();
        let len = self.dst.len();
        let mut pos = 0;

        while pos + 2 * width <= len {
            let d0 = V::load_unaligned(&self.dst[pos..]);
            let r0 = V::load_unaligned(&self.rhs[pos..]);
            let d1 = V::load_unaligned(&self.dst[pos + width..]);
            let r1 = V::load_unaligned(&self.rhs[pos + width..]);

            let (o0, o1) = if self.sub {
                (d0 - r0, d1 - r1)
            } else {
                (d0 + r0, d1 + r1)
            };

            o0.store_unaligned(&mut self.dst[pos..]);
            o1.store_unaligned(&mut self.dst[pos + width..]);
            pos += 2 * width;
        }

        while pos + width <= len {
            let d = V::load_unaligned(&self.dst[pos..]);
            let r = V::load_unaligned(&self.rhs[pos..]);
            let out = if self.sub { d - r } else { d + r };

            out.store_unaligned(&mut self.dst[pos..]);
            pos += width;
        }

        let rem = len - pos;

        if rem > 0 {
            let d = V::load_masked(&self.dst[pos..], rem, S::ZERO);
            let r = V::load_masked(&self.rhs[pos..], rem, S::ZERO);
            let out = if self.sub { d - r } else { d + r };

            out.store_masked(&mut self.dst[pos..], rem);
        }
    }
}

struct NegSliceKernel<'a, S> {
    src: &'a [S],
    dst: &'a mut [S],
}

impl<S: Float> lanes::SimdKernel<S> for NegSliceKernel<'_, S> {
    type Output = ();

    #[inline]
    fn run<V: lanes::SimdVector<Scalar = S>>(self) {
        let width = V::lanes();
        let len = self.src.len();
        let mut pos = 0;

        while pos + width <= len {
            (-V::load_unaligned(&self.src[pos..])).store_unaligned(&mut self.dst[pos..]);
            pos += width;
        }

        let rem = len - pos;

        if rem > 0 {
            (-V::load_masked(&self.src[pos..], rem, S::ZERO))
                .store_masked(&mut self.dst[pos..], rem);
        }
    }
}

struct ScaleAssignF64Kernel<'a> {
    dst: &'a mut [f64],
    scale: f64,
}

impl lanes::SimdKernel<f64> for ScaleAssignF64Kernel<'_> {
    type Output = ();

    #[inline]
    fn run<V: lanes::SimdVector<Scalar = f64>>(self) {
        let width = V::lanes();
        let len = self.dst.len();
        let vs = V::splat(self.scale);
        let mut pos = 0;

        while pos + 2 * width <= len {
            let d0 = V::load_unaligned(&self.dst[pos..]);
            let d1 = V::load_unaligned(&self.dst[pos + width..]);

            (d0 * vs).store_unaligned(&mut self.dst[pos..]);
            (d1 * vs).store_unaligned(&mut self.dst[pos + width..]);
            pos += 2 * width;
        }

        while pos + width <= len {
            let d = V::load_unaligned(&self.dst[pos..]);

            (d * vs).store_unaligned(&mut self.dst[pos..]);
            pos += width;
        }

        let rem = len - pos;

        if rem > 0 {
            let d = V::load_masked(&self.dst[pos..], rem, 0.0);

            (d * vs).store_masked(&mut self.dst[pos..], rem);
        }
    }
}

#[inline]
fn scale_assign_f64_dispatch(dst: &mut [f64], scale: f64) {
    lanes::dispatch_simd_f64(ScaleAssignF64Kernel { dst, scale });
}

struct AxpyOutKernel<'a, S> {
    a: S,
    x: &'a [S],
    y: &'a [S],
    dst: &'a mut [S],
}

impl<S: Float> lanes::SimdKernel<S> for AxpyOutKernel<'_, S> {
    type Output = ();

    #[inline]
    fn run<V: lanes::SimdVector<Scalar = S>>(self) {
        let width = V::lanes();
        let len = self.x.len();
        let va = V::splat(self.a);
        let mut pos = 0;

        while pos + 2 * width <= len {
            let x0 = V::load_unaligned(&self.x[pos..]);
            let y0 = V::load_unaligned(&self.y[pos..]);
            let x1 = V::load_unaligned(&self.x[pos + width..]);
            let y1 = V::load_unaligned(&self.y[pos + width..]);

            (va * x0 + y0).store_unaligned(&mut self.dst[pos..]);
            (va * x1 + y1).store_unaligned(&mut self.dst[pos + width..]);
            pos += 2 * width;
        }

        while pos + width <= len {
            let vx = V::load_unaligned(&self.x[pos..]);
            let vy = V::load_unaligned(&self.y[pos..]);

            (va * vx + vy).store_unaligned(&mut self.dst[pos..]);
            pos += width;
        }

        let rem = len - pos;

        if rem > 0 {
            let vx = V::load_masked(&self.x[pos..], rem, S::ZERO);
            let vy = V::load_masked(&self.y[pos..], rem, S::ZERO);

            (va * vx + vy).store_masked(&mut self.dst[pos..], rem);
        }
    }
}

macro_rules! kernels {
    (
        $f:ty,
        $dispatch:path,
        $scale_assign:path,
        $scale:ident, $affine:ident,
        $axpy:ident, $axpby:ident, $fma:ident,
        $abs:ident, $clamp:ident, $prefix_sum:ident,
        $finite:ident, $extrema:ident, $max_abs:ident,
        $sum:ident, $sum_abs:ident, $dot:ident, $dot2:ident, $norm_l2:ident $(,)?
    ) => {
        impl SimdScalar for $f {}

        impl Kernels for $f {
            #[inline]
            fn linear(src: &[Self], dst: &mut [Self], scale: f64, divide: bool) {
                backend::$scale(src, dst, scale, divide);
            }

            #[inline]
            fn scale_assign(dst: &mut [Self], scale: f64) {
                $scale_assign(dst, scale);
            }

            #[inline]
            fn affine(src: &[Self], dst: &mut [Self], scale: f64, offset: f64, inverse: bool) {
                backend::$affine(src, dst, scale, offset, inverse);
            }

            #[inline]
            fn add_slice(a: &[Self], b: &[Self], dst: &mut [Self]) {
                $dispatch(BinarySliceKernel {
                    op: BinaryOp::Add,
                    a,
                    b,
                    dst,
                });
            }

            #[inline]
            fn sub_slice(a: &[Self], b: &[Self], dst: &mut [Self]) {
                $dispatch(BinarySliceKernel {
                    op: BinaryOp::Sub,
                    a,
                    b,
                    dst,
                });
            }

            #[inline]
            fn mul_slice(a: &[Self], b: &[Self], dst: &mut [Self]) {
                $dispatch(BinarySliceKernel {
                    op: BinaryOp::Mul,
                    a,
                    b,
                    dst,
                });
            }

            #[inline]
            fn div_slice(a: &[Self], b: &[Self], dst: &mut [Self]) {
                $dispatch(BinarySliceKernel {
                    op: BinaryOp::Div,
                    a,
                    b,
                    dst,
                });
            }

            #[inline]
            fn neg_slice(src: &[Self], dst: &mut [Self]) {
                $dispatch(NegSliceKernel { src, dst });
            }

            #[inline]
            fn min_slice(a: &[Self], b: &[Self], dst: &mut [Self]) {
                $dispatch(BinarySliceKernel {
                    op: BinaryOp::Min,
                    a,
                    b,
                    dst,
                });
            }

            #[inline]
            fn max_slice(a: &[Self], b: &[Self], dst: &mut [Self]) {
                $dispatch(BinarySliceKernel {
                    op: BinaryOp::Max,
                    a,
                    b,
                    dst,
                });
            }

            #[inline]
            fn add_assign_slice(dst: &mut [Self], rhs: &[Self]) {
                $dispatch(InPlaceBinaryKernel {
                    sub: false,
                    dst,
                    rhs,
                });
            }

            #[inline]
            fn sub_assign_slice(dst: &mut [Self], rhs: &[Self]) {
                $dispatch(InPlaceBinaryKernel {
                    sub: true,
                    dst,
                    rhs,
                });
            }

            #[inline]
            fn axpy(a: Self, x: &[Self], y: &mut [Self]) {
                backend::$axpy(a, x, y);
            }

            #[inline]
            fn axpy_out(a: Self, x: &[Self], y: &[Self], dst: &mut [Self]) {
                $dispatch(AxpyOutKernel { a, x, y, dst });
            }

            #[inline]
            fn axpby(a: Self, x: &[Self], b: Self, y: &[Self], dst: &mut [Self]) {
                backend::$axpby(a, x, b, y, dst);
            }

            #[inline]
            fn fma(a: &[Self], b: &[Self], c: &[Self], dst: &mut [Self]) {
                backend::$fma(a, b, c, dst);
            }

            #[inline]
            fn abs_slice(src: &[Self], dst: &mut [Self]) {
                backend::$abs(src, dst);
            }

            #[inline]
            fn clamp_slice(src: &[Self], dst: &mut [Self], lo: Self, hi: Self) {
                backend::$clamp(src, dst, lo, hi);
            }

            #[inline]
            fn prefix_sum(src: &[Self], dst: &mut [Self]) {
                backend::$prefix_sum(src, dst);
            }

            #[inline]
            fn finite(src: &[Self]) -> bool {
                backend::$finite(src)
            }

            #[inline]
            fn extrema(src: &[Self]) -> Option<(Self, Self)> {
                backend::$extrema(src)
            }

            #[inline]
            fn max_abs_val(src: &[Self]) -> Option<Self> {
                backend::$max_abs(src)
            }

            #[inline]
            fn sum(src: &[Self]) -> Self {
                backend::$sum(src)
            }

            #[inline]
            fn sum_abs_val(src: &[Self]) -> Self {
                backend::$sum_abs(src)
            }

            #[inline]
            fn dot(a: &[Self], b: &[Self]) -> Self {
                backend::$dot(a, b)
            }

            #[inline]
            fn dot2_val(a: &[Self], b: &[Self]) -> Self {
                backend::$dot2(a, b)
            }

            #[inline]
            fn l2_norm(src: &[Self]) -> Self {
                backend::$norm_l2(src)
            }
        }
    };
}

kernels!(
    f32,
    lanes::dispatch_simd_f32,
    backend::scale_assign_f32,
    linear_scale_f32,
    affine_f32,
    axpy_f32,
    axpby_f32,
    fma_f32,
    abs_f32,
    clamp_f32,
    prefix_sum_f32,
    all_finite_f32,
    min_max_f32,
    max_abs_f32,
    sum_blocked_neumaier_f32,
    sum_abs_f32,
    dot_blocked_neumaier_f32,
    dot2_f32,
    norm_l2_f32,
);

kernels!(
    f64,
    lanes::dispatch_simd_f64,
    scale_assign_f64_dispatch,
    linear_scale_f64,
    affine_f64,
    axpy_f64,
    axpby_f64,
    fma_f64,
    abs_f64,
    clamp_f64,
    prefix_sum_f64,
    all_finite_f64,
    min_max_f64,
    max_abs_f64,
    sum_blocked_neumaier_f64,
    sum_abs_f64,
    dot_blocked_neumaier_f64,
    dot2_f64,
    norm_l2_f64,
);

pub use broomstick_sum::LengthMismatch;

/// Uniform error alias for slice length mismatches in this crate.
pub type Error = LengthMismatch;

/// Multiply each input by the scale with binary64 intermediates.
///
/// # Errors
///
/// A length mismatch leaves the destination unchanged.
#[inline]
pub fn scale_into<F: SimdScalar>(
    src: &[F],
    dst: &mut [F],
    scale: f64,
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    F::linear(src, dst, scale, false);
    Ok(())
}

/// Multiply each element of `dst` in place by `scale` using binary64 intermediates,
/// matching [`scale_into`] bit-for-bit with zero heap allocations.
#[inline]
pub fn scale_assign_into<F: SimdScalar>(dst: &mut [F], scale: f64) {
    F::scale_assign(dst, scale);
}

/// Divide by the supplied divisor directly, including IEEE division by zero.
///
/// # Errors
///
/// A length mismatch leaves the destination unchanged.
#[inline]
pub fn divide_into<F: SimdScalar>(
    src: &[F],
    dst: &mut [F],
    divisor: f64,
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    F::linear(src, dst, divisor, true);
    Ok(())
}

/// Compute `x * scale + offset` for each input using binary64 intermediates.
///
/// Reuse the output buffer across calls. No temporary allocation is needed.
///
/// # Errors
///
/// A length mismatch leaves the destination unchanged.
///
/// # Examples
///
/// ```
#[cfg_attr(
    any(doc, doctest),
    doc = "use broomstick_simd::{LengthMismatch, affine_into};"
)]
#[cfg_attr(
    not(any(doc, doctest)),
    doc = "use broomstick::simd::{LengthMismatch, affine_into};"
)]
///
/// fn main() -> Result<(), LengthMismatch> {
///     let mut fahrenheit = [0_f64; 2];
///     affine_into(&[0., 100.], &mut fahrenheit, 1.8, 32.)?;
///     assert_eq!(fahrenheit, [32., 212.]);
///     Ok(())
/// }
/// ```
#[inline]
pub fn affine_into<F: SimdScalar>(
    src: &[F],
    dst: &mut [F],
    scale: f64,
    offset: f64,
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    F::affine(src, dst, scale, offset, false);
    Ok(())
}

/// Compute `(x - offset) / scale` for each input using binary64 intermediates.
///
/// # Errors
///
/// A length mismatch leaves the destination unchanged.
#[inline]
pub fn inverse_affine_into<F: SimdScalar>(
    src: &[F],
    dst: &mut [F],
    scale: f64,
    offset: f64,
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    F::affine(src, dst, scale, offset, true);
    Ok(())
}

/// Compute `dst[i] = a[i] + b[i]` elementwise using the widest active SIMD backend.
///
/// # Errors
///
/// Any length mismatch leaves `dst` unchanged.
#[inline]
pub fn add_into<F: SimdScalar>(a: &[F], b: &[F], dst: &mut [F]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(a.len(), b.len())?;
    LengthMismatch::check(a.len(), dst.len())?;
    F::add_slice(a, b, dst);
    Ok(())
}

/// Compute `dst[i] = a[i] - b[i]` elementwise using the widest active SIMD backend.
///
/// # Errors
///
/// Any length mismatch leaves `dst` unchanged.
#[inline]
pub fn sub_into<F: SimdScalar>(a: &[F], b: &[F], dst: &mut [F]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(a.len(), b.len())?;
    LengthMismatch::check(a.len(), dst.len())?;
    F::sub_slice(a, b, dst);
    Ok(())
}

/// Compute `dst[i] = a[i] * b[i]` elementwise using the widest active SIMD backend.
///
/// # Errors
///
/// Any length mismatch leaves `dst` unchanged.
#[inline]
pub fn mul_into<F: SimdScalar>(a: &[F], b: &[F], dst: &mut [F]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(a.len(), b.len())?;
    LengthMismatch::check(a.len(), dst.len())?;
    F::mul_slice(a, b, dst);
    Ok(())
}

/// Compute `dst[i] = a[i] / b[i]` elementwise using the widest active SIMD backend.
///
/// # Errors
///
/// Any length mismatch leaves `dst` unchanged.
#[inline]
pub fn div_into<F: SimdScalar>(a: &[F], b: &[F], dst: &mut [F]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(a.len(), b.len())?;
    LengthMismatch::check(a.len(), dst.len())?;
    F::div_slice(a, b, dst);
    Ok(())
}

/// Compute `dst[i] = -src[i]` elementwise (flipping the IEEE sign bit) using SIMD.
///
/// # Errors
///
/// A length mismatch leaves `dst` unchanged.
#[inline]
pub fn neg_into<F: SimdScalar>(src: &[F], dst: &mut [F]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    F::neg_slice(src, dst);
    Ok(())
}

/// Compute `dst[i] = min(a[i], b[i])` (ignoring single `NaN`, preferring `-0.0`) using SIMD.
///
/// # Errors
///
/// Any length mismatch leaves `dst` unchanged.
#[inline]
pub fn min_into<F: SimdScalar>(a: &[F], b: &[F], dst: &mut [F]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(a.len(), b.len())?;
    LengthMismatch::check(a.len(), dst.len())?;
    F::min_slice(a, b, dst);
    Ok(())
}

/// Compute `dst[i] = max(a[i], b[i])` (ignoring single `NaN`, preferring `+0.0`) using SIMD.
///
/// # Errors
///
/// Any length mismatch leaves `dst` unchanged.
#[inline]
pub fn max_into<F: SimdScalar>(a: &[F], b: &[F], dst: &mut [F]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(a.len(), b.len())?;
    LengthMismatch::check(a.len(), dst.len())?;
    F::max_slice(a, b, dst);
    Ok(())
}

/// Update `dst[i] += rhs[i]` in place using the widest active SIMD backend.
///
/// # Errors
///
/// A length mismatch leaves `dst` unchanged.
#[inline]
pub fn add_assign_into<F: SimdScalar>(dst: &mut [F], rhs: &[F]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(dst.len(), rhs.len())?;
    F::add_assign_slice(dst, rhs);
    Ok(())
}

/// Update `dst[i] -= rhs[i]` in place using the widest active SIMD backend.
///
/// # Errors
///
/// A length mismatch leaves `dst` unchanged.
#[inline]
pub fn sub_assign_into<F: SimdScalar>(dst: &mut [F], rhs: &[F]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(dst.len(), rhs.len())?;
    F::sub_assign_slice(dst, rhs);
    Ok(())
}

/// Update `y[i] = a * x[i] + y[i]` in place using IEEE working-precision
/// multiply and add (bit-identical across all SIMD backends).
///
/// # Errors
///
/// A length mismatch leaves `y` unchanged.
#[inline]
pub fn axpy_into<F: SimdScalar>(a: F, x: &[F], y: &mut [F]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(x.len(), y.len())?;
    F::axpy(a, x, y);
    Ok(())
}

/// Compute `dst[i] = a * x[i] + y[i]` using IEEE working-precision multiply and add
/// without a redundant multiply by `1.0` on `y` (bit-identical across all SIMD backends).
///
/// # Errors
///
/// Any length mismatch leaves `dst` unchanged.
#[inline]
pub fn axpy_out_into<F: SimdScalar>(
    a: F,
    x: &[F],
    y: &[F],
    dst: &mut [F],
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(x.len(), y.len())?;
    LengthMismatch::check(x.len(), dst.len())?;
    F::axpy_out(a, x, y, dst);
    Ok(())
}

/// Compute `dst[i] = a * x[i] + b * y[i]` using IEEE working-precision
/// arithmetic (bit-identical across all SIMD backends).
///
/// When `b == 1.0`, dispatches directly to the `a * x + y` fast path without multiplying `y`
/// by `1.0`, preserving exact IEEE-754 bit-identity.
///
/// # Errors
///
/// Any length mismatch leaves `dst` unchanged.
#[inline]
pub fn axpby_into<F: SimdScalar>(
    a: F,
    x: &[F],
    b: F,
    y: &[F],
    dst: &mut [F],
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(x.len(), y.len())?;
    LengthMismatch::check(x.len(), dst.len())?;

    if b == F::ONE {
        F::axpy_out(a, x, y, dst);
    } else {
        F::axpby(a, x, b, y, dst);
    }

    Ok(())
}

/// Compute single-rounding IEEE fused multiply-add `dst[i] = a[i].mul_add(b[i], c[i])`.
///
/// # Errors
///
/// Any length mismatch leaves `dst` unchanged.
#[inline]
pub fn fma_into<F: SimdScalar>(
    a: &[F],
    b: &[F],
    c: &[F],
    dst: &mut [F],
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(a.len(), b.len())?;
    LengthMismatch::check(a.len(), c.len())?;
    LengthMismatch::check(a.len(), dst.len())?;
    F::fma(a, b, c, dst);
    Ok(())
}

/// Clear the sign bit of each element (`dst[i] = |src[i]|`).
///
/// # Errors
///
/// A length mismatch leaves `dst` unchanged.
#[inline]
pub fn abs_into<F: SimdScalar>(src: &[F], dst: &mut [F]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    F::abs_slice(src, dst);
    Ok(())
}

/// Clamp each element of `src` to `[lo, hi]`, preserving `NaN` elements.
///
/// # Panics
///
/// Panics if `!(lo <= hi)` (matching `f64::clamp` / `f32::clamp`).
///
/// # Errors
///
/// A length mismatch leaves `dst` unchanged (checked before evaluating bounds).
#[inline]
pub fn clamp_into<F: SimdScalar>(
    src: &[F],
    dst: &mut [F],
    lo: F,
    hi: F,
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    assert!(lo <= hi, "clamp bounds must satisfy lo <= hi");
    F::clamp_slice(src, dst, lo, hi);
    Ok(())
}

/// Compute the inclusive compensated (Neumaier) running prefix sum into `dst`.
///
/// # Errors
///
/// A length mismatch leaves `dst` unchanged.
#[inline]
pub fn prefix_sum_into<F: SimdScalar>(src: &[F], dst: &mut [F]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    F::prefix_sum(src, dst);
    Ok(())
}

/// Whether every element is finite.
#[inline]
pub fn all_finite<F: SimdScalar>(x: &[F]) -> bool {
    F::finite(x)
}

/// Extrema, ignoring NaNs unless all elements are NaN. Empty slices return `None`.
#[inline]
pub fn min_max<F: SimdScalar>(x: &[F]) -> Option<(F, F)> {
    F::extrema(x)
}

/// Maximum absolute value (`L∞` norm), ignoring NaNs unless all elements are
/// NaN (which returns `Some(NaN)`). Empty slices return `None`.
#[inline]
pub fn max_abs<F: SimdScalar>(x: &[F]) -> Option<F> {
    F::max_abs_val(x)
}

/// Sum with four independent Neumaier compensation lanes.
#[inline]
pub fn sum_blocked_neumaier<F: SimdScalar>(x: &[F]) -> F {
    F::sum(x)
}

/// Sum of absolute values (`L1` norm) with four independent Neumaier lanes.
#[inline]
pub fn sum_abs<F: SimdScalar>(x: &[F]) -> F {
    F::sum_abs_val(x)
}

/// Four-lane compensated dot product of two equal-length slices.
///
/// # Errors
///
/// Returns [`LengthMismatch`] for unequal input lengths.
#[inline]
pub fn dot_blocked_neumaier<F: SimdScalar>(x: &[F], y: &[F]) -> Result<F, LengthMismatch> {
    LengthMismatch::check(x.len(), y.len())?;
    Ok(F::dot(x, y))
}

/// Vectorized Ogita–Rump–Oishi `Dot2` compensated inner product using hardware FMA
/// `TwoProd` + `TwoSum` across NEON (`8 × f64` / `16 × f32`), AVX2+FMA, and AVX-512F.
///
/// Achieves `~106`-bit effective precision in `f64` (`<= 1 ULP` on ill-conditioned
/// vectors with condition numbers up to `κ ≈ 10^16`) with zero heap allocations.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `x` and `y` have different lengths.
#[inline]
pub fn dot2<F: SimdScalar>(x: &[F], y: &[F]) -> Result<F, LengthMismatch> {
    LengthMismatch::check(x.len(), y.len())?;
    Ok(F::dot2_val(x, y))
}

/// Overflow/underflow-safe 4-lane compensated Euclidean (`L2`) norm.
///
/// Returns `0.0` for empty slices, `NaN` if any element is `NaN`, and `+inf`
/// if any element is infinite (with no `NaN`).
#[inline]
pub fn norm_l2<F: SimdScalar>(x: &[F]) -> F {
    F::l2_norm(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mismatch_is_atomic() {
        let mut y = [42f32; 2];
        let err = LengthMismatch {
            expected: 1,
            actual: 2,
        };

        assert_eq!(scale_into(&[1.], &mut y, 5.), Err(err));
        assert_eq!(divide_into(&[1.], &mut y, 2.), Err(err));
        assert_eq!(affine_into(&[1.], &mut y, 2., 3.), Err(err));
        assert_eq!(inverse_affine_into(&[1.], &mut y, 2., 3.), Err(err));
        assert_eq!(axpy_into(2.0_f32, &[1.], &mut y), Err(err));
        assert_eq!(axpy_out_into(2.0_f32, &[1.], &[1.], &mut y), Err(err));
        assert_eq!(axpby_into(2.0_f32, &[1.], 3.0, &[1.], &mut y), Err(err));
        assert_eq!(fma_into(&[1.], &[1.], &[1.], &mut y), Err(err));
        assert_eq!(abs_into(&[1.], &mut y), Err(err));
        assert_eq!(clamp_into(&[1.], &mut y, 0.0, 1.0), Err(err));
        assert_eq!(prefix_sum_into(&[1.], &mut y), Err(err));
        assert_eq!(dot_blocked_neumaier(&[1.], &y), Err(err));
        assert_eq!(y, [42.; 2]);
    }

    #[test]
    fn forward_inverse_scans_linear_combos_and_norms() {
        let x = [-1.0_f64, 0.0, 1.0, 2.0, 3.0];
        let mut y = [0.0_f64; 5];
        let mut z = [0.0_f64; 5];

        affine_into(&x, &mut y, 2., 5.).unwrap();
        inverse_affine_into(&y, &mut z, 2., 5.).unwrap();

        assert_eq!(z, x);
        assert!(all_finite(&z));
        assert_eq!(min_max(&z), Some((-1., 3.)));
        assert_eq!(max_abs(&z), Some(3.0));
        assert_eq!(sum_blocked_neumaier(&z), 5.);
        assert_eq!(sum_abs(&z), 7.0);

        // Compensated prefix sum retains tiny increment across 1e16 cancellation.
        let mut ps = [0.0_f64; 4];
        prefix_sum_into(&[1e16_f64, 1.0, -1e16, 2.0], &mut ps).unwrap();
        assert_eq!(ps, [1e16, 1e16, 1.0, 3.0]);

        // axpy, axpby, fma, abs, clamp
        let mut acc = [10.0_f64, 20.0, 30.0, 40.0, 50.0];
        axpy_into(2.0, &x, &mut acc).unwrap();
        assert_eq!(acc, [8.0, 20.0, 32.0, 44.0, 56.0]);

        let mut comb = [0.0_f64; 5];
        axpby_into(2.0, &x, -1.0, &acc, &mut comb).unwrap();
        assert_eq!(comb, [-10.0, -20.0, -30.0, -40.0, -50.0]);

        // True single-rounding FMA: (1 + eps) * (1 - eps) - 1 == -eps^2
        let e = f64::EPSILON;
        let mut fma_out = [0.0_f64; 1];
        fma_into(&[1.0 + e], &[1.0 - e], &[-1.0], &mut fma_out).unwrap();
        assert_eq!(fma_out[0], -e * e);

        let mut abs_out = [0.0_f64; 5];
        abs_into(&x, &mut abs_out).unwrap();
        assert_eq!(abs_out, [1.0, 0.0, 1.0, 2.0, 3.0]);

        let mut clamp_out = [0.0_f64; 5];
        clamp_into(&[-5.0, -0.5, 0.5, 5.0, f64::NAN], &mut clamp_out, 0.0, 1.0).unwrap();
        assert_eq!(clamp_out[..4], [0.0, 0.0, 0.5, 1.0]);
        assert!(clamp_out[4].is_nan());

        // Overflow/underflow-safe L2 norm in both precisions.
        assert_eq!(norm_l2::<f64>(&[]), 0.0);
        assert_eq!(norm_l2(&[3.0_f64, 4.0]), 5.0);
        assert!((norm_l2(&[3.0e300_f64, 4.0e300]) / 5.0e300 - 1.0).abs() <= 2.0 * f64::EPSILON);
        assert!((norm_l2(&[3.0e-300_f64, 4.0e-300]) / 5.0e-300 - 1.0).abs() <= 2.0 * f64::EPSILON);
        assert_eq!(norm_l2(&[f64::from_bits(1)]), f64::from_bits(1));
        assert_eq!(norm_l2(&[f32::from_bits(1)]), f32::from_bits(1));
        assert!((norm_l2(&[3.0e35_f32, 4.0e35]) / 5.0e35 - 1.0).abs() <= 2.0 * f32::EPSILON);
        assert!(norm_l2(&[f64::INFINITY, f64::NAN]).is_nan());
        assert_eq!(norm_l2(&[1.0_f64, f64::NEG_INFINITY]), f64::INFINITY);

        // Elementwise binary and unary slice ops across odd lengths.
        let a = [-2.0_f64, -0.0, 1.5, 4.0, f64::NAN, 7.0, -3.5];
        let b = [1.0_f64, 0.0, -0.5, 2.0, 3.0, -2.0, 3.5];
        let mut out = [0.0_f64; 7];

        add_into(&a, &b, &mut out).unwrap();
        assert_eq!(out[0], -1.0);
        assert_eq!(out[6], 0.0);

        sub_into(&a, &b, &mut out).unwrap();
        assert_eq!(out[0], -3.0);

        mul_into(&a, &b, &mut out).unwrap();
        assert_eq!(out[3], 8.0);

        div_into(&a, &b, &mut out).unwrap();
        assert_eq!(out[3], 2.0);

        neg_into(&b, &mut out).unwrap();
        assert_eq!(out[0], -1.0);
        assert_eq!(out[1].to_bits(), (-0.0_f64).to_bits());

        min_into(&a, &b, &mut out).unwrap();
        assert_eq!(out[1].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(out[4], 3.0);

        max_into(&a, &b, &mut out).unwrap();
        assert_eq!(out[1].to_bits(), 0.0_f64.to_bits());
        assert_eq!(out[4], 3.0);

        let mut acc_ip = [1.0_f64, 2.0, 3.0, 4.0, 5.0];
        add_assign_into(&mut acc_ip, &[10.0, 20.0, 30.0, 40.0, 50.0]).unwrap();
        assert_eq!(acc_ip, [11.0, 22.0, 33.0, 44.0, 55.0]);

        sub_assign_into(&mut acc_ip, &[1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        assert_eq!(acc_ip, [10.0, 20.0, 30.0, 40.0, 50.0]);

        // scale_assign_into matches scale_into bit-for-bit for both f64 and f32 across odd lengths.
        let mut s_ref64 = [0.0_f64; 7];
        let mut s_ip64 = a;
        scale_into(&a, &mut s_ref64, 0.375_123_456_789).unwrap();
        scale_assign_into(&mut s_ip64, 0.375_123_456_789);
        for i in 0..a.len() {
            assert_eq!(s_ip64[i].is_nan(), s_ref64[i].is_nan());
            if !s_ip64[i].is_nan() {
                assert_eq!(s_ip64[i].to_bits(), s_ref64[i].to_bits());
            }
        }

        let a32: [f32; 7] = a.map(|v| v as f32);
        let mut s_ref32 = [0.0_f32; 7];
        let mut s_ip32 = a32;
        scale_into(&a32, &mut s_ref32, 1.0e-7 / 3.0).unwrap();
        scale_assign_into(&mut s_ip32, 1.0e-7 / 3.0);
        for i in 0..a32.len() {
            assert_eq!(s_ip32[i].is_nan(), s_ref32[i].is_nan());
            if !s_ip32[i].is_nan() {
                assert_eq!(s_ip32[i].to_bits(), s_ref32[i].to_bits());
            }
        }

        // axpy_out_into and axpby_into(b = 1.0) match portable axpby bit-for-bit (including -0.0).
        let mut axo = [0.0_f64; 7];
        let mut axb1 = [0.0_f64; 7];
        let mut axp_ref = [0.0_f64; 7];
        axpy_out_into(2.5, &a, &b, &mut axo).unwrap();
        axpby_into(2.5, &a, 1.0, &b, &mut axb1).unwrap();
        portable::axpby_f64(2.5, &a, 1.0, &b, &mut axp_ref);
        for i in 0..a.len() {
            assert_eq!(axo[i].is_nan(), axp_ref[i].is_nan());
            assert_eq!(axb1[i].is_nan(), axp_ref[i].is_nan());
            if !axp_ref[i].is_nan() {
                assert_eq!(axo[i].to_bits(), axp_ref[i].to_bits());
                assert_eq!(axb1[i].to_bits(), axp_ref[i].to_bits());
            }
        }
    }
}

#[cfg(all(
    test,
    not(miri),
    any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
mod parity_tests;

#[cfg(all(test, target_arch = "x86_64", not(miri)))]
mod parity_tests_dq_vl;

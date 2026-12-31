//! Width-agnostic SIMD lane traits (`SimdVector`, `SimdF64`, `SimdF32`, `FixedWidthSimd`),
//! concrete register-lane vector types (`F64x2/4/8`, `F32x4/8/16`), and runtime ISA dispatch
//! (`SimdKernel`, `dispatch_simd_f64`, `dispatch_simd_f32`).
//!
//! Every lane type implements [`broomstick_core::BranchlessReal`] with in-register
//! `<= 1 ULP` elementary and compact-model operations that produce **bit-for-bit identical**
//! results across portable scalar, ARM NEON, x86_64 AVX2+FMA, x86_64 AVX-512F, and
//! `wasm32` `simd128` backends.

pub use broomstick_core::{BranchlessMask, BranchlessReal};

use crate::LengthMismatch;

#[macro_use]
mod elem_math;

pub mod portable;

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod neon;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
mod wasm;

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod x86_64;

#[cfg(all(target_arch = "aarch64", not(miri)))]
pub use neon::{
    F32x4, F32x8, F32x16, F64x2, F64x4, F64x8, Mask32x4, Mask32x8, Mask32x16, Mask64x2, Mask64x4,
    Mask64x8,
};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
pub use wasm::{
    F32x4, F32x8, F32x16, F64x2, F64x4, F64x8, Mask32x4, Mask32x8, Mask32x16, Mask64x2, Mask64x4,
    Mask64x8,
};

#[cfg(all(target_arch = "x86_64", not(miri)))]
pub use x86_64::{
    F32x4, F32x8, F32x16, F64x2, F64x4, F64x8, Mask32x4, Mask32x8, Mask32x16, Mask64x2, Mask64x4,
    Mask64x8,
};

#[cfg(any(
    miri,
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))
))]
pub use portable::{
    PortableF32x4 as F32x4, PortableF32x8 as F32x8, PortableF32x16 as F32x16,
    PortableF64x2 as F64x2, PortableF64x4 as F64x4, PortableF64x8 as F64x8,
    PortableMask32x4 as Mask32x4, PortableMask32x8 as Mask32x8, PortableMask32x16 as Mask32x16,
    PortableMask64x2 as Mask64x2, PortableMask64x4 as Mask64x4, PortableMask64x8 as Mask64x8,
};

/// Active hardware SIMD instruction-set backend detected at compile time or runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SimdBackend {
    /// Pure-Rust portable scalar fallback (`#![forbid(unsafe_code)]`).
    Portable,
    /// `aarch64` 128-bit ARM NEON.
    Neon,
    /// `aarch64` Scalable Vector Extension (SVE / SVE2).
    Sve,
    /// `x86_64` 256-bit AVX2 + FMA.
    Avx2Fma,
    /// `x86_64` 512-bit AVX-512F + AVX2 + FMA.
    Avx512F,
    /// `wasm32` 128-bit `simd128`.
    WasmSimd128,
}

/// Return the widest SIMD backend active on the current CPU and target configuration.
#[inline]
#[must_use]
pub fn active_backend() -> SimdBackend {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if crate::avx512::has_avx512f() {
            return SimdBackend::Avx512F;
        }

        if crate::x86_64::has_avx2_fma() {
            return SimdBackend::Avx2Fma;
        }
    }

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        if crate::sve::has_sve() {
            return SimdBackend::Sve;
        }

        return SimdBackend::Neon;
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        return SimdBackend::WasmSimd128;
    }

    #[allow(unreachable_code)]
    SimdBackend::Portable
}

/// Compile-time fixed-width SIMD register subtrait for fixed-block AoSoA padding
/// and array interchange (`from_array` / `to_array`).
pub trait FixedWidthSimd: BranchlessReal {
    /// Fixed number of scalar lanes known at compile time.
    const LANES: usize;

    /// Scalar element type (`f64` or `f32`).
    type Scalar: Copy;

    /// Fixed-length array representation (`[Self::Scalar; LANES]`).
    type Array: Copy;

    /// Construct a vector from a fixed-size lane array.
    fn from_array(array: Self::Array) -> Self;

    /// Extract all lanes into a fixed-size array.
    fn to_array(self) -> Self::Array;
}

/// Width-agnostic SIMD register vector supporting runtime lane counts (VLA-ready
/// for future SVE registers), masked tail loads/stores, reductions, and zero-alloc
/// chunked transforms.
pub trait SimdVector: BranchlessReal {
    /// Scalar element type (`f64` or `f32`).
    type Scalar: Copy;

    /// Runtime lane count for this SIMD register type.
    fn lanes() -> usize;

    /// Broadcast `value` across every lane.
    fn splat(value: Self::Scalar) -> Self;

    /// Load `Self::lanes()` contiguous elements from `src`.
    ///
    /// # Panics
    ///
    /// Panics if `src.len() < Self::lanes()`.
    fn load_unaligned(src: &[Self::Scalar]) -> Self;

    /// Store `Self::lanes()` contiguous elements into `dst`.
    ///
    /// # Panics
    ///
    /// Panics if `dst.len() < Self::lanes()`.
    fn store_unaligned(self, dst: &mut [Self::Scalar]);

    /// Load up to `active_lanes` elements from `src`, filling inactive upper lanes with `fill`.
    fn load_masked(src: &[Self::Scalar], active_lanes: usize, fill: Self::Scalar) -> Self;

    /// Store the first `min(active_lanes, Self::lanes(), dst.len())` lanes into `dst`.
    fn store_masked(self, dst: &mut [Self::Scalar], active_lanes: usize);

    /// Deterministic binary-tree sum across all lanes.
    fn reduce_sum(self) -> Self::Scalar;

    /// IEEE-754 `minNum` reduction across all lanes (ignoring single `NaN`, preferring `-0.0`).
    fn reduce_min(self) -> Self::Scalar;

    /// IEEE-754 `maxNum` reduction across all lanes (ignoring single `NaN`, preferring `+0.0`).
    fn reduce_max(self) -> Self::Scalar;

    /// Apply `f` across `src` in full SIMD chunks plus a masked tail into `dst` with zero allocations.
    ///
    /// Inactive tail lanes are padded with `src[i]` (an in-domain input value) so cold edge
    /// fallbacks are not spuriously triggered on tail chunks.
    ///
    /// # Errors
    ///
    /// Returns [`LengthMismatch`] without modifying `dst` if `src.len() != dst.len()`.
    #[inline]
    fn for_each_chunk(
        src: &[Self::Scalar],
        dst: &mut [Self::Scalar],
        mut f: impl FnMut(Self) -> Self,
    ) -> Result<(), LengthMismatch> {
        LengthMismatch::check(src.len(), dst.len())?;

        let width = Self::lanes();
        let mut pos = 0;

        while pos + width <= src.len() {
            let v = Self::load_unaligned(&src[pos..]);
            f(v).store_unaligned(&mut dst[pos..]);
            pos += width;
        }

        let rem = src.len() - pos;

        if rem > 0 {
            let v = Self::load_masked(&src[pos..], rem, src[pos]);
            f(v).store_masked(&mut dst[pos..], rem);
        }

        Ok(())
    }
}

/// Width-agnostic `f64` SIMD register trait extending [`BranchlessReal`].
pub trait SimdF64: SimdVector<Scalar = f64> {}

impl<V: SimdVector<Scalar = f64>> SimdF64 for V {}

/// Width-agnostic `f32` SIMD register trait extending [`BranchlessReal`].
pub trait SimdF32: SimdVector<Scalar = f32> {}

impl<V: SimdVector<Scalar = f32>> SimdF32 for V {}

/// Polymorphic width-agnostic SIMD kernel executed by [`dispatch_simd_f64`] or
/// [`dispatch_simd_f32`] at the widest hardware register width supported by the CPU.
pub trait SimdKernel<S> {
    /// Return type produced by the kernel.
    type Output;

    /// Run the kernel with the selected width-agnostic SIMD register type `V`.
    fn run<V: SimdVector<Scalar = S>>(self) -> Self::Output;
}

/// Dispatch a width-agnostic `f64` [`SimdKernel`] to the widest active hardware ISA
/// (`AVX-512F` -> `AVX2+FMA` -> `NEON` / `WASM simd128` -> `Portable`).
#[inline]
pub fn dispatch_simd_f64<K: SimdKernel<f64>>(kernel: K) -> K::Output {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        x86_64::dispatch_f64(kernel)
    }

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        kernel.run::<F64x2>()
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        kernel.run::<F64x2>()
    }

    #[cfg(any(
        miri,
        not(any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128")
        ))
    ))]
    {
        kernel.run::<portable::PortableF64x4>()
    }
}

/// Dispatch a width-agnostic `f32` [`SimdKernel`] to the widest active hardware ISA
/// (`AVX-512F` -> `AVX2+FMA` -> `NEON` / `WASM simd128` -> `Portable`).
#[inline]
pub fn dispatch_simd_f32<K: SimdKernel<f32>>(kernel: K) -> K::Output {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        x86_64::dispatch_f32(kernel)
    }

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        kernel.run::<F32x4>()
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        kernel.run::<F32x4>()
    }

    #[cfg(any(
        miri,
        not(any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128")
        ))
    ))]
    {
        kernel.run::<portable::PortableF32x8>()
    }
}

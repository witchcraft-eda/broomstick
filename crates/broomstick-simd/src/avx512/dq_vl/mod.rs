//! `x86_64` AVX-512F + AVX-512DQ + AVX-512VL kernels matching [`crate::portable`] bit-for-bit.
//!
//! Improvements over baseline AVX-512F:
//! - Single-instruction `VFPCLASSPD`/`VFPCLASSPS` (`avx512dq`) finiteness & signed-zero masks,
//! - FP-domain `VANDNPD`/`VANDNPS` (`avx512dq`) and `_mm512_extractf32x8_ps` / `_mm512_insertf32x8`,
//! - Branchless `k`-masked ZMM/YMM tails (`_mm512_maskz_loadu_pd/ps`, `_mm512_mask_storeu_pd/ps`,
//!   `_mm256_maskz_loadu_ps`, `_mm256_mask_storeu_ps`) eliminating AVX2/scalar tail cleanup loops,
//! - Outlined `#[cold]` 64-byte-aligned non-temporal streaming stores (`_mm512_stream_pd` /
//!   `_mm512_stream_ps` + `_mm_sfence()`) when output size exceeds `L3 / 2`.
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::x86_64::*;

mod f32;
mod f64;
mod scans;

pub(crate) use f32::{
    abs_f32, affine_f32, axpby_f32, axpy_f32, clamp_f32, fma_f32, linear_scale_f32,
};
#[cfg(test)]
pub(crate) use f32::{
    abs_f32_stream, affine_f32_stream, axpby_f32_stream, axpy_f32_stream, clamp_f32_stream,
    fma_f32_stream, linear_scale_f32_stream,
};
pub(crate) use f64::{
    abs_f64, affine_f64, axpby_f64, axpy_f64, clamp_f64, fma_f64, linear_scale_f64,
};
#[cfg(test)]
pub(crate) use f64::{
    abs_f64_stream, affine_f64_stream, axpby_f64_stream, axpy_f64_stream, clamp_f64_stream,
    fma_f64_stream, linear_scale_f64_stream,
};
pub(crate) use scans::{
    all_finite_f32, all_finite_f64, max_abs_f32, max_abs_f64, min_max_f32, min_max_f64,
};

#[inline(always)]
pub(super) fn tail_mask_f64(rem_len: usize) -> __mmask8 {
    debug_assert!((1..8).contains(&rem_len));
    (1_u8 << rem_len) - 1
}

#[inline(always)]
pub(super) fn tail_mask_f32(rem_len: usize) -> __mmask16 {
    debug_assert!((1..16).contains(&rem_len));
    (1_u16 << rem_len) - 1
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline(always)]
pub(super) unsafe fn store_pd<const STREAM: bool>(ptr: *mut f64, v: __m512d) {
    // SAFETY: Caller guarantees `ptr` is valid for 8 `f64` (and 64-byte aligned when `STREAM`).
    unsafe {
        if STREAM {
            _mm512_stream_pd(ptr, v);
        } else {
            _mm512_storeu_pd(ptr, v);
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline(always)]
pub(super) unsafe fn store_ps<const STREAM: bool>(ptr: *mut f32, v: __m512) {
    // SAFETY: Caller guarantees `ptr` is valid for 16 `f32` (and 64-byte aligned when `STREAM`).
    unsafe {
        if STREAM {
            _mm512_stream_ps(ptr, v);
        } else {
            _mm512_storeu_ps(ptr, v);
        }
    }
}

//! AVX-512F+DQ+VL scans (`all_finite`, `min_max`, `max_abs`) using `VFPCLASSPD`/`VFPCLASSPS`
//! and branchless `k`-masked tails.
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::x86_64::*;

use super::{tail_mask_f32, tail_mask_f64};

/// `VFPCLASSPD`/`VFPCLASSPS` immediate matching QNaN (`0x01`), `+Inf` (`0x08`),
/// `-Inf` (`0x10`), and SNaN (`0x80`).
const NONFINITE_CLASS: i32 = 0x99;
const POS_ZERO_CLASS: i32 = 0x02;
const NEG_ZERO_CLASS: i32 = 0x04;

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn all_finite_f64(values: &[f64]) -> bool {
    let (chunks32, tail32) = values.as_chunks::<32>();

    for chunk in chunks32 {
        // SAFETY: Each chunk holds 32 `f64`; `VFPCLASSPD(0x99)` flags QNaN/SNaN/±Inf in 1 op.
        unsafe {
            let p = chunk.as_ptr();
            let bad = _mm512_fpclass_pd_mask::<NONFINITE_CLASS>(_mm512_loadu_pd(p))
                | _mm512_fpclass_pd_mask::<NONFINITE_CLASS>(_mm512_loadu_pd(p.add(8)))
                | _mm512_fpclass_pd_mask::<NONFINITE_CLASS>(_mm512_loadu_pd(p.add(16)))
                | _mm512_fpclass_pd_mask::<NONFINITE_CLASS>(_mm512_loadu_pd(p.add(24)));
            if bad != 0 {
                return false;
            }
        }
    }

    let (chunks8, rem) = tail32.as_chunks::<8>();
    for chunk in chunks8 {
        // SAFETY: Each chunk holds 8 `f64` elements.
        unsafe {
            if _mm512_fpclass_pd_mask::<NONFINITE_CLASS>(_mm512_loadu_pd(chunk.as_ptr())) != 0 {
                return false;
            }
        }
    }

    if !rem.is_empty() {
        let k = tail_mask_f64(rem.len());
        // SAFETY: `k` activates only `0..rem.len()` lanes; zero-masked lanes are `+0.0` (finite).
        unsafe {
            let v = _mm512_maskz_loadu_pd(k, rem.as_ptr());
            if _mm512_mask_fpclass_pd_mask::<NONFINITE_CLASS>(k, v) != 0 {
                return false;
            }
        }
    }

    true
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn all_finite_f32(values: &[f32]) -> bool {
    let (chunks64, tail64) = values.as_chunks::<64>();

    for chunk in chunks64 {
        // SAFETY: Each chunk holds 64 `f32`; `VFPCLASSPS(0x99)` flags QNaN/SNaN/±Inf in 1 op.
        unsafe {
            let p = chunk.as_ptr();
            let bad = _mm512_fpclass_ps_mask::<NONFINITE_CLASS>(_mm512_loadu_ps(p))
                | _mm512_fpclass_ps_mask::<NONFINITE_CLASS>(_mm512_loadu_ps(p.add(16)))
                | _mm512_fpclass_ps_mask::<NONFINITE_CLASS>(_mm512_loadu_ps(p.add(32)))
                | _mm512_fpclass_ps_mask::<NONFINITE_CLASS>(_mm512_loadu_ps(p.add(48)));
            if bad != 0 {
                return false;
            }
        }
    }

    let (chunks16, rem) = tail64.as_chunks::<16>();
    for chunk in chunks16 {
        // SAFETY: Each chunk holds 16 `f32` elements.
        unsafe {
            if _mm512_fpclass_ps_mask::<NONFINITE_CLASS>(_mm512_loadu_ps(chunk.as_ptr())) != 0 {
                return false;
            }
        }
    }

    if !rem.is_empty() {
        let k = tail_mask_f32(rem.len());
        // SAFETY: `k` activates only `0..rem.len()` lanes; zero-masked lanes are `+0.0` (finite).
        unsafe {
            let v = _mm512_maskz_loadu_ps(k, rem.as_ptr());
            if _mm512_mask_fpclass_ps_mask::<NONFINITE_CLASS>(k, v) != 0 {
                return false;
            }
        }
    }

    true
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
unsafe fn contains_fpclass_f64<const CLASS: i32>(values: &[f64]) -> bool {
    let (chunks8, rem) = values.as_chunks::<8>();
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL; each chunk holds 8 `f64` elements.
    unsafe {
        for chunk in chunks8 {
            if _mm512_fpclass_pd_mask::<CLASS>(_mm512_loadu_pd(chunk.as_ptr())) != 0 {
                return true;
            }
        }
        if !rem.is_empty() {
            let k = tail_mask_f64(rem.len());
            let v = _mm512_maskz_loadu_pd(k, rem.as_ptr());
            if _mm512_mask_fpclass_pd_mask::<CLASS>(k, v) != 0 {
                return true;
            }
        }
    }
    false
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
unsafe fn contains_fpclass_f32<const CLASS: i32>(values: &[f32]) -> bool {
    let (chunks16, rem) = values.as_chunks::<16>();
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL; each chunk holds 16 `f32` elements.
    unsafe {
        for chunk in chunks16 {
            if _mm512_fpclass_ps_mask::<CLASS>(_mm512_loadu_ps(chunk.as_ptr())) != 0 {
                return true;
            }
        }
        if !rem.is_empty() {
            let k = tail_mask_f32(rem.len());
            let v = _mm512_maskz_loadu_ps(k, rem.as_ptr());
            if _mm512_mask_fpclass_ps_mask::<CLASS>(k, v) != 0 {
                return true;
            }
        }
    }
    false
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn reduce_min_non_nan_pd(v: __m512d) -> f64 {
    let lo = _mm512_castpd512_pd256(v);
    let hi = _mm512_extractf64x4_pd::<1>(v);
    let v4 = _mm256_min_pd(hi, lo);
    let v2 = _mm_min_pd(_mm256_extractf128_pd::<1>(v4), _mm256_castpd256_pd128(v4));
    let v1 = _mm_min_sd(_mm_unpackhi_pd(v2, v2), v2);
    _mm_cvtsd_f64(v1)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn reduce_max_non_nan_pd(v: __m512d) -> f64 {
    let lo = _mm512_castpd512_pd256(v);
    let hi = _mm512_extractf64x4_pd::<1>(v);
    let v4 = _mm256_max_pd(hi, lo);
    let v2 = _mm_max_pd(_mm256_extractf128_pd::<1>(v4), _mm256_castpd256_pd128(v4));
    let v1 = _mm_max_sd(_mm_unpackhi_pd(v2, v2), v2);
    _mm_cvtsd_f64(v1)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn reduce_min_non_nan_ps(v: __m512) -> f32 {
    let lo = _mm512_castps512_ps256(v);
    let hi = _mm512_extractf32x8_ps::<1>(v);
    let v8 = _mm256_min_ps(hi, lo);
    let v4 = _mm_min_ps(_mm256_extractf128_ps::<1>(v8), _mm256_castps256_ps128(v8));
    let v2 = _mm_min_ps(_mm_movehl_ps(v4, v4), v4);
    let v1 = _mm_min_ss(_mm_shuffle_ps::<0x55>(v2, v2), v2);
    _mm_cvtss_f32(v1)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn reduce_max_non_nan_ps(v: __m512) -> f32 {
    let lo = _mm512_castps512_ps256(v);
    let hi = _mm512_extractf32x8_ps::<1>(v);
    let v8 = _mm256_max_ps(hi, lo);
    let v4 = _mm_max_ps(_mm256_extractf128_ps::<1>(v8), _mm256_castps256_ps128(v8));
    let v2 = _mm_max_ps(_mm_movehl_ps(v4, v4), v4);
    let v1 = _mm_max_ss(_mm_shuffle_ps::<0x55>(v2, v2), v2);
    _mm_cvtss_f32(v1)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn min_max_f64(values: &[f64]) -> Option<(f64, f64)> {
    if values.is_empty() {
        return None;
    }

    let (chunks16, rem16) = values.as_chunks::<16>();
    let (chunks8, rem) = rem16.as_chunks::<8>();

    // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `VMINPD`/`VMAXPD` ignore NaNs in source operand 1,
    // masked tail updates only active lanes, and `VFPCLASSPD` resolves exact signed-zero ties.
    unsafe {
        let mut vmin0 = _mm512_set1_pd(f64::INFINITY);
        let mut vmax0 = _mm512_set1_pd(f64::NEG_INFINITY);
        let mut vmin1 = vmin0;
        let mut vmax1 = vmax0;

        for chunk in chunks16 {
            let x0 = _mm512_loadu_pd(chunk.as_ptr());
            let x1 = _mm512_loadu_pd(chunk.as_ptr().add(8));
            vmin0 = _mm512_min_pd(x0, vmin0);
            vmax0 = _mm512_max_pd(x0, vmax0);
            vmin1 = _mm512_min_pd(x1, vmin1);
            vmax1 = _mm512_max_pd(x1, vmax1);
        }

        for chunk in chunks8 {
            let x = _mm512_loadu_pd(chunk.as_ptr());
            vmin0 = _mm512_min_pd(x, vmin0);
            vmax0 = _mm512_max_pd(x, vmax0);
        }

        if !rem.is_empty() {
            let k = tail_mask_f64(rem.len());
            let x = _mm512_maskz_loadu_pd(k, rem.as_ptr());
            vmin0 = _mm512_mask_min_pd(vmin0, k, x, vmin0);
            vmax0 = _mm512_mask_max_pd(vmax0, k, x, vmax0);
        }

        let mut mn = reduce_min_non_nan_pd(_mm512_min_pd(vmin1, vmin0));
        let mut mx = reduce_max_non_nan_pd(_mm512_max_pd(vmax1, vmax0));

        if mn > mx {
            return Some((f64::NAN, f64::NAN));
        }

        if mn == 0.0 && mn.is_sign_positive() && contains_fpclass_f64::<NEG_ZERO_CLASS>(values) {
            mn = -0.0;
        }
        if mx == 0.0 && mx.is_sign_negative() && contains_fpclass_f64::<POS_ZERO_CLASS>(values) {
            mx = 0.0;
        }

        Some((mn, mx))
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn min_max_f32(values: &[f32]) -> Option<(f32, f32)> {
    if values.is_empty() {
        return None;
    }

    let (chunks32, rem32) = values.as_chunks::<32>();
    let (chunks16, rem) = rem32.as_chunks::<16>();

    // SAFETY: Caller guaranteed AVX-512F+DQ+VL; see `min_max_f64`.
    unsafe {
        let mut vmin0 = _mm512_set1_ps(f32::INFINITY);
        let mut vmax0 = _mm512_set1_ps(f32::NEG_INFINITY);
        let mut vmin1 = vmin0;
        let mut vmax1 = vmax0;

        for chunk in chunks32 {
            let x0 = _mm512_loadu_ps(chunk.as_ptr());
            let x1 = _mm512_loadu_ps(chunk.as_ptr().add(16));
            vmin0 = _mm512_min_ps(x0, vmin0);
            vmax0 = _mm512_max_ps(x0, vmax0);
            vmin1 = _mm512_min_ps(x1, vmin1);
            vmax1 = _mm512_max_ps(x1, vmax1);
        }

        for chunk in chunks16 {
            let x = _mm512_loadu_ps(chunk.as_ptr());
            vmin0 = _mm512_min_ps(x, vmin0);
            vmax0 = _mm512_max_ps(x, vmax0);
        }

        if !rem.is_empty() {
            let k = tail_mask_f32(rem.len());
            let x = _mm512_maskz_loadu_ps(k, rem.as_ptr());
            vmin0 = _mm512_mask_min_ps(vmin0, k, x, vmin0);
            vmax0 = _mm512_mask_max_ps(vmax0, k, x, vmax0);
        }

        let mut mn = reduce_min_non_nan_ps(_mm512_min_ps(vmin1, vmin0));
        let mut mx = reduce_max_non_nan_ps(_mm512_max_ps(vmax1, vmax0));

        if mn > mx {
            return Some((f32::NAN, f32::NAN));
        }

        if mn == 0.0 && mn.is_sign_positive() && contains_fpclass_f32::<NEG_ZERO_CLASS>(values) {
            mn = -0.0;
        }
        if mx == 0.0 && mx.is_sign_negative() && contains_fpclass_f32::<POS_ZERO_CLASS>(values) {
            mx = 0.0;
        }

        Some((mn, mx))
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn max_abs_f64(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }

    let (chunks16, rem16) = values.as_chunks::<16>();
    let (chunks8, rem) = rem16.as_chunks::<8>();

    // SAFETY: Caller guaranteed AVX-512F+DQ+VL; FP-domain `VANDNPD` clears bit 63 and
    // masked tail updates only active lanes.
    unsafe {
        let sign_mask = _mm512_set1_pd(-0.0);
        let mut vmax0 = _mm512_set1_pd(-1.0);
        let mut vmax1 = vmax0;

        for chunk in chunks16 {
            let a0 = _mm512_andnot_pd(sign_mask, _mm512_loadu_pd(chunk.as_ptr()));
            let a1 = _mm512_andnot_pd(sign_mask, _mm512_loadu_pd(chunk.as_ptr().add(8)));
            vmax0 = _mm512_max_pd(a0, vmax0);
            vmax1 = _mm512_max_pd(a1, vmax1);
        }

        for chunk in chunks8 {
            let a = _mm512_andnot_pd(sign_mask, _mm512_loadu_pd(chunk.as_ptr()));
            vmax0 = _mm512_max_pd(a, vmax0);
        }

        if !rem.is_empty() {
            let k = tail_mask_f64(rem.len());
            let a = _mm512_andnot_pd(sign_mask, _mm512_maskz_loadu_pd(k, rem.as_ptr()));
            vmax0 = _mm512_mask_max_pd(vmax0, k, a, vmax0);
        }

        let mx = reduce_max_non_nan_pd(_mm512_max_pd(vmax1, vmax0));
        if mx < 0.0 { Some(f64::NAN) } else { Some(mx) }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn max_abs_f32(values: &[f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }

    let (chunks32, rem32) = values.as_chunks::<32>();
    let (chunks16, rem) = rem32.as_chunks::<16>();

    // SAFETY: Caller guaranteed AVX-512F+DQ+VL; see `max_abs_f64`.
    unsafe {
        let sign_mask = _mm512_set1_ps(-0.0);
        let mut vmax0 = _mm512_set1_ps(-1.0);
        let mut vmax1 = vmax0;

        for chunk in chunks32 {
            let a0 = _mm512_andnot_ps(sign_mask, _mm512_loadu_ps(chunk.as_ptr()));
            let a1 = _mm512_andnot_ps(sign_mask, _mm512_loadu_ps(chunk.as_ptr().add(16)));
            vmax0 = _mm512_max_ps(a0, vmax0);
            vmax1 = _mm512_max_ps(a1, vmax1);
        }

        for chunk in chunks16 {
            let a = _mm512_andnot_ps(sign_mask, _mm512_loadu_ps(chunk.as_ptr()));
            vmax0 = _mm512_max_ps(a, vmax0);
        }

        if !rem.is_empty() {
            let k = tail_mask_f32(rem.len());
            let a = _mm512_andnot_ps(sign_mask, _mm512_maskz_loadu_ps(k, rem.as_ptr()));
            vmax0 = _mm512_mask_max_ps(vmax0, k, a, vmax0);
        }

        let mx = reduce_max_non_nan_ps(_mm512_max_ps(vmax1, vmax0));
        if mx < 0.0 { Some(f32::NAN) } else { Some(mx) }
    }
}

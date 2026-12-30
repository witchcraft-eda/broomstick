#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::x86_64::*;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Elementary as _;
use broomstick_sum::lanes::BlockedCompensated;

use super::{F32_ABS_MASK, F64_ABS_MASK};
use crate::{
    F32_EXP_MASK, F32_HI_INV_SCALE, F32_HI_SCALE, F32_HI_THRESH, F32_LO_INV_SCALE, F32_LO_SCALE,
    F32_LO_THRESH, F64_EXP_MASK, F64_HI_INV_SCALE, F64_HI_SCALE, F64_HI_THRESH, F64_LO_INV_SCALE,
    F64_LO_SCALE, F64_LO_THRESH,
};

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn contains_bits_f64(values: &[f64], target: u64) -> bool {
    let (chunks8, rem) = values.as_chunks::<8>();
    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA; each chunk holds 8 contiguous `f64`.
    unsafe {
        let vt = _mm512_set1_epi64(target as i64);
        for chunk in chunks8 {
            let bits = _mm512_castpd_si512(_mm512_loadu_pd(chunk.as_ptr()));
            if _mm512_cmpeq_epi64_mask(bits, vt) != 0 {
                return true;
            }
        }
    }
    rem.iter().any(|v| v.to_bits() == target)
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn contains_bits_f32(values: &[f32], target: u32) -> bool {
    let (chunks16, rem) = values.as_chunks::<16>();
    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA; each chunk holds 16 contiguous `f32`.
    unsafe {
        let vt = _mm512_set1_epi32(target as i32);
        for chunk in chunks16 {
            let bits = _mm512_castps_si512(_mm512_loadu_ps(chunk.as_ptr()));
            if _mm512_cmpeq_epi32_mask(bits, vt) != 0 {
                return true;
            }
        }
    }
    rem.iter().any(|v| v.to_bits() == target)
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn reduce_min_non_nan_pd(v: __m512d) -> f64 {
    let lo = _mm512_castpd512_pd256(v);
    let hi = _mm512_extractf64x4_pd::<1>(v);
    let v4 = _mm256_min_pd(hi, lo);
    let v2 = _mm_min_pd(_mm256_extractf128_pd::<1>(v4), _mm256_castpd256_pd128(v4));
    let v1 = _mm_min_sd(_mm_unpackhi_pd(v2, v2), v2);
    _mm_cvtsd_f64(v1)
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn reduce_max_non_nan_pd(v: __m512d) -> f64 {
    let lo = _mm512_castpd512_pd256(v);
    let hi = _mm512_extractf64x4_pd::<1>(v);
    let v4 = _mm256_max_pd(hi, lo);
    let v2 = _mm_max_pd(_mm256_extractf128_pd::<1>(v4), _mm256_castpd256_pd128(v4));
    let v1 = _mm_max_sd(_mm_unpackhi_pd(v2, v2), v2);
    _mm_cvtsd_f64(v1)
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn reduce_min_non_nan_ps(v: __m512) -> f32 {
    // Extracting the upper 256 bits via `extractf64x4` avoids requiring AVX-512DQ.
    let lo = _mm512_castps512_ps256(v);
    let hi = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v)));
    let v8 = _mm256_min_ps(hi, lo);
    let v4 = _mm_min_ps(_mm256_extractf128_ps::<1>(v8), _mm256_castps256_ps128(v8));
    let v2 = _mm_min_ps(_mm_movehl_ps(v4, v4), v4);
    let v1 = _mm_min_ss(_mm_shuffle_ps::<0x55>(v2, v2), v2);
    _mm_cvtss_f32(v1)
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn reduce_max_non_nan_ps(v: __m512) -> f32 {
    let lo = _mm512_castps512_ps256(v);
    let hi = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v)));
    let v8 = _mm256_max_ps(hi, lo);
    let v4 = _mm_max_ps(_mm256_extractf128_ps::<1>(v8), _mm256_castps256_ps128(v8));
    let v2 = _mm_max_ps(_mm_movehl_ps(v4, v4), v4);
    let v1 = _mm_max_ss(_mm_shuffle_ps::<0x55>(v2, v2), v2);
    _mm_cvtss_f32(v1)
}

/// 2× unrolled 8-wide AVX-512F NaN-ignoring, signed-zero-exact `min_max` over `f64` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn min_max_f64(values: &[f64]) -> Option<(f64, f64)> {
    if values.is_empty() {
        return None;
    }

    let (chunks16, rem16) = values.as_chunks::<16>();
    let (chunks8, rem) = rem16.as_chunks::<8>();

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA.
    // `VMINPD(x, acc)` returns `acc` whenever `x` is NaN (since `NaN < acc` is false),
    // and initializing `vmin = +inf`, `vmax = -inf` keeps every accumulator lane non-NaN.
    // `mn > mx` after reducing the entire slice holds iff every element was NaN; signed-zero
    // ties are resolved exactly when `mn == +0.0` or `mx == -0.0`.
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

        let mut mn = reduce_min_non_nan_pd(_mm512_min_pd(vmin1, vmin0));
        let mut mx = reduce_max_non_nan_pd(_mm512_max_pd(vmax1, vmax0));

        for &v in rem {
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
        }

        if mn > mx {
            return Some((f64::NAN, f64::NAN));
        }

        if mn == 0.0 && mn.is_sign_positive() && contains_bits_f64(values, (-0.0_f64).to_bits()) {
            mn = -0.0;
        }
        if mx == 0.0 && mx.is_sign_negative() && contains_bits_f64(values, 0.0_f64.to_bits()) {
            mx = 0.0;
        }

        Some((mn, mx))
    }
}

/// 2× unrolled 16-wide AVX-512F NaN-ignoring, signed-zero-exact `min_max` over `f32` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn min_max_f32(values: &[f32]) -> Option<(f32, f32)> {
    if values.is_empty() {
        return None;
    }

    let (chunks32, rem32) = values.as_chunks::<32>();
    let (chunks16, rem) = rem32.as_chunks::<16>();

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA; see `min_max_f64` proof above.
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

        let mut mn = reduce_min_non_nan_ps(_mm512_min_ps(vmin1, vmin0));
        let mut mx = reduce_max_non_nan_ps(_mm512_max_ps(vmax1, vmax0));

        for &v in rem {
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
        }

        if mn > mx {
            return Some((f32::NAN, f32::NAN));
        }

        if mn == 0.0 && mn.is_sign_positive() && contains_bits_f32(values, (-0.0_f32).to_bits()) {
            mn = -0.0;
        }
        if mx == 0.0 && mx.is_sign_negative() && contains_bits_f32(values, 0.0_f32.to_bits()) {
            mx = 0.0;
        }

        Some((mn, mx))
    }
}

/// 2× unrolled 8-wide AVX-512F NaN-ignoring `max_abs` (`L∞` norm) over `f64` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn max_abs_f64(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }

    let (chunks16, rem16) = values.as_chunks::<16>();
    let (chunks8, rem) = rem16.as_chunks::<8>();

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA.
    // Every non-NaN element has `|x| >= +0.0 > -1.0` with sign bit 0 (eliminating `-0.0`),
    // while `VMAXPD(abs_x, acc)` ignores NaN in `abs_x`. Thus `mx < 0.0` holds iff all
    // elements were NaN, matching `portable::max_abs_f64` bit-for-bit.
    unsafe {
        let abs_mask = _mm512_set1_epi64(F64_ABS_MASK);
        let mut vmax0 = _mm512_set1_pd(-1.0);
        let mut vmax1 = vmax0;

        for chunk in chunks16 {
            let a0 = _mm512_castsi512_pd(_mm512_and_si512(
                _mm512_castpd_si512(_mm512_loadu_pd(chunk.as_ptr())),
                abs_mask,
            ));
            let a1 = _mm512_castsi512_pd(_mm512_and_si512(
                _mm512_castpd_si512(_mm512_loadu_pd(chunk.as_ptr().add(8))),
                abs_mask,
            ));
            vmax0 = _mm512_max_pd(a0, vmax0);
            vmax1 = _mm512_max_pd(a1, vmax1);
        }

        for chunk in chunks8 {
            let a = _mm512_castsi512_pd(_mm512_and_si512(
                _mm512_castpd_si512(_mm512_loadu_pd(chunk.as_ptr())),
                abs_mask,
            ));
            vmax0 = _mm512_max_pd(a, vmax0);
        }

        let mut mx = reduce_max_non_nan_pd(_mm512_max_pd(vmax1, vmax0));

        for &v in rem {
            let a = f64::from_bits(v.to_bits() & !(1_u64 << 63));
            if a > mx {
                mx = a;
            }
        }

        if mx < 0.0 { Some(f64::NAN) } else { Some(mx) }
    }
}

/// 2× unrolled 16-wide AVX-512F NaN-ignoring `max_abs` (`L∞` norm) over `f32` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn max_abs_f32(values: &[f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }

    let (chunks32, rem32) = values.as_chunks::<32>();
    let (chunks16, rem) = rem32.as_chunks::<16>();

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA; see `max_abs_f64` proof above.
    unsafe {
        let abs_mask = _mm512_set1_epi32(F32_ABS_MASK);
        let mut vmax0 = _mm512_set1_ps(-1.0);
        let mut vmax1 = vmax0;

        for chunk in chunks32 {
            let a0 = _mm512_castsi512_ps(_mm512_and_si512(
                _mm512_castps_si512(_mm512_loadu_ps(chunk.as_ptr())),
                abs_mask,
            ));
            let a1 = _mm512_castsi512_ps(_mm512_and_si512(
                _mm512_castps_si512(_mm512_loadu_ps(chunk.as_ptr().add(16))),
                abs_mask,
            ));
            vmax0 = _mm512_max_ps(a0, vmax0);
            vmax1 = _mm512_max_ps(a1, vmax1);
        }

        for chunk in chunks16 {
            let a = _mm512_castsi512_ps(_mm512_and_si512(
                _mm512_castps_si512(_mm512_loadu_ps(chunk.as_ptr())),
                abs_mask,
            ));
            vmax0 = _mm512_max_ps(a, vmax0);
        }

        let mut mx = reduce_max_non_nan_ps(_mm512_max_ps(vmax1, vmax0));

        for &v in rem {
            let a = f32::from_bits(v.to_bits() & !(1_u32 << 31));
            if a > mx {
                mx = a;
            }
        }

        if mx < 0.0 { Some(f32::NAN) } else { Some(mx) }
    }
}

// ---------------------------------------------------------------------------
// Bit-identical ZMM-pipelined 4-lane Neumaier reductions
// ---------------------------------------------------------------------------

/// Advance a 4-lane `f64` Neumaier state by two consecutive 4-element blocks packed
/// into one 512-bit ZMM register `[val0 | val1]`.
///
/// Both error-free compensation terms `[err0 | err1]` are computed in parallel across
/// all 8 ZMM lanes without FMA contraction, then folded sequentially into `corr` so the
/// state is bit-identical to [`super::portable`] whenever all running sums remain finite.
/// By monotonicity of IEEE-754 non-finiteness, if any lane's sum becomes non-finite it
/// remains non-finite through completion, where `BlockedCompensated::total` folds sums
/// directly and ignores `corr`.
#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn neumaier_step_2x4_pd<const NONNEG: bool>(
    sum: &mut __m256d,
    corr: &mut __m256d,
    v_zmm: __m512d,
    abs_mask: __m512i,
) {
    let val0 = _mm512_castpd512_pd256(v_zmm);
    let val1 = _mm512_extractf64x4_pd::<1>(v_zmm);

    let s0 = *sum;
    let next0 = _mm256_add_pd(s0, val0);
    let next1 = _mm256_add_pd(next0, val1);
    *sum = next1;

    let s_zmm = _mm512_insertf64x4::<1>(_mm512_castpd256_pd512(s0), next0);
    let n_zmm = _mm512_insertf64x4::<1>(_mm512_castpd256_pd512(next0), next1);

    let ge_mask = if NONNEG {
        _mm512_cmp_pd_mask::<_CMP_GE_OQ>(s_zmm, v_zmm)
    } else {
        let abs_s = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(s_zmm), abs_mask));
        let abs_v = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(v_zmm), abs_mask));
        _mm512_cmp_pd_mask::<_CMP_GE_OQ>(abs_s, abs_v)
    };

    let big = _mm512_mask_blend_pd(ge_mask, v_zmm, s_zmm);
    let small = _mm512_mask_blend_pd(ge_mask, s_zmm, v_zmm);
    let err_zmm = _mm512_add_pd(_mm512_sub_pd(big, n_zmm), small);

    let err0 = _mm512_castpd512_pd256(err_zmm);
    let err1 = _mm512_extractf64x4_pd::<1>(err_zmm);
    let c0 = _mm256_add_pd(*corr, err0);
    *corr = _mm256_add_pd(c0, err1);
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn neumaier_step_1x4_pd<const NONNEG: bool>(
    sum: &mut __m256d,
    corr: &mut __m256d,
    val: __m256d,
    sign_mask: __m256d,
) {
    let s0 = *sum;
    let next = _mm256_add_pd(s0, val);
    *sum = next;

    let sum_ge_val = if NONNEG {
        _mm256_cmp_pd::<_CMP_GE_OQ>(s0, val)
    } else {
        let abs_sum = _mm256_andnot_pd(sign_mask, s0);
        let abs_val = _mm256_andnot_pd(sign_mask, val);
        _mm256_cmp_pd::<_CMP_GE_OQ>(abs_sum, abs_val)
    };

    let big = _mm256_blendv_pd(val, s0, sum_ge_val);
    let small = _mm256_blendv_pd(s0, val, sum_ge_val);
    let err = _mm256_add_pd(_mm256_sub_pd(big, next), small);
    *corr = _mm256_add_pd(*corr, err);
}

/// Advance a 4-lane `f32` Neumaier state by four consecutive 4-element blocks packed
/// into one 512-bit ZMM register `[b0 | b1 | b2 | b3]`, computing all four compensation
/// error vectors in parallel across all 16 ZMM lanes.
#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn neumaier_step_4x4_ps<const NONNEG: bool>(
    sum: &mut __m128,
    corr: &mut __m128,
    v_zmm: __m512,
    abs_mask: __m512i,
) {
    let b0 = _mm512_castps512_ps128(v_zmm);
    let b1 = _mm512_extractf32x4_ps::<1>(v_zmm);
    let b2 = _mm512_extractf32x4_ps::<2>(v_zmm);
    let b3 = _mm512_extractf32x4_ps::<3>(v_zmm);

    let s0 = *sum;
    let n0 = _mm_add_ps(s0, b0);
    let n1 = _mm_add_ps(n0, b1);
    let n2 = _mm_add_ps(n1, b2);
    let n3 = _mm_add_ps(n2, b3);
    *sum = n3;

    let s01 = _mm512_insertf32x4::<1>(_mm512_castps128_ps512(s0), n0);
    let s012 = _mm512_insertf32x4::<2>(s01, n1);
    let s_zmm = _mm512_insertf32x4::<3>(s012, n2);

    // Shift `[s0, n0, n1, n2]` right by 4 dwords (128 bits) and pull `n3` into lane 3.
    let n_zmm = _mm512_castsi512_ps(_mm512_alignr_epi32::<4>(
        _mm512_castps_si512(_mm512_castps128_ps512(n3)),
        _mm512_castps_si512(s_zmm),
    ));

    let ge_mask = if NONNEG {
        _mm512_cmp_ps_mask::<_CMP_GE_OQ>(s_zmm, v_zmm)
    } else {
        let abs_s = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(s_zmm), abs_mask));
        let abs_v = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v_zmm), abs_mask));
        _mm512_cmp_ps_mask::<_CMP_GE_OQ>(abs_s, abs_v)
    };

    let big = _mm512_mask_blend_ps(ge_mask, v_zmm, s_zmm);
    let small = _mm512_mask_blend_ps(ge_mask, s_zmm, v_zmm);
    let err_zmm = _mm512_add_ps(_mm512_sub_ps(big, n_zmm), small);

    let e0 = _mm512_castps512_ps128(err_zmm);
    let e1 = _mm512_extractf32x4_ps::<1>(err_zmm);
    let e2 = _mm512_extractf32x4_ps::<2>(err_zmm);
    let e3 = _mm512_extractf32x4_ps::<3>(err_zmm);

    let c0 = _mm_add_ps(*corr, e0);
    let c1 = _mm_add_ps(c0, e1);
    let c2 = _mm_add_ps(c1, e2);
    *corr = _mm_add_ps(c2, e3);
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn neumaier_step_1x4_ps<const NONNEG: bool>(
    sum: &mut __m128,
    corr: &mut __m128,
    val: __m128,
    sign_mask: __m128,
) {
    let s0 = *sum;
    let next = _mm_add_ps(s0, val);
    *sum = next;

    let sum_ge_val = if NONNEG {
        _mm_cmp_ps::<_CMP_GE_OQ>(s0, val)
    } else {
        let abs_sum = _mm_andnot_ps(sign_mask, s0);
        let abs_val = _mm_andnot_ps(sign_mask, val);
        _mm_cmp_ps::<_CMP_GE_OQ>(abs_sum, abs_val)
    };

    let big = _mm_blendv_ps(val, s0, sum_ge_val);
    let small = _mm_blendv_ps(s0, val, sum_ge_val);
    let err = _mm_add_ps(_mm_sub_ps(big, next), small);
    *corr = _mm_add_ps(*corr, err);
}

/// Bit-identical 2×4-lane AVX-512F compensated Neumaier sum over `f64` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn sum_blocked_neumaier_f64(values: &[f64]) -> f64 {
    let (chunks8, rem8) = values.as_chunks::<8>();
    let (chunks4, rem) = rem8.as_chunks::<4>();
    let mut sums = [0.0_f64; 4];
    let mut corrs = [0.0_f64; 4];

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA; chunks hold 8 and 4 `f64` values.
    unsafe {
        let abs_mask = _mm512_set1_epi64(F64_ABS_MASK);
        let sign_mask256 = _mm256_set1_pd(-0.0);
        let mut s = _mm256_setzero_pd();
        let mut c = _mm256_setzero_pd();

        for chunk in chunks8 {
            neumaier_step_2x4_pd::<false>(
                &mut s,
                &mut c,
                _mm512_loadu_pd(chunk.as_ptr()),
                abs_mask,
            );
        }

        for chunk in chunks4 {
            neumaier_step_1x4_pd::<false>(
                &mut s,
                &mut c,
                _mm256_loadu_pd(chunk.as_ptr()),
                sign_mask256,
            );
        }

        _mm256_storeu_pd(sums.as_mut_ptr(), s);
        _mm256_storeu_pd(corrs.as_mut_ptr(), c);
    }

    let mut state = BlockedCompensated::from_lanes(sums, corrs);
    for &v in rem {
        state.add(v);
    }
    state.total()
}

/// Bit-identical 4×4-lane AVX-512F compensated Neumaier sum over `f32` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn sum_blocked_neumaier_f32(values: &[f32]) -> f32 {
    let (chunks16, rem16) = values.as_chunks::<16>();
    let (chunks4, rem) = rem16.as_chunks::<4>();
    let mut sums = [0.0_f32; 4];
    let mut corrs = [0.0_f32; 4];

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA; chunks hold 16 and 4 `f32` values.
    unsafe {
        let abs_mask = _mm512_set1_epi32(F32_ABS_MASK);
        let sign_mask128 = _mm_set1_ps(-0.0);
        let mut s = _mm_setzero_ps();
        let mut c = _mm_setzero_ps();

        for chunk in chunks16 {
            neumaier_step_4x4_ps::<false>(
                &mut s,
                &mut c,
                _mm512_loadu_ps(chunk.as_ptr()),
                abs_mask,
            );
        }

        for chunk in chunks4 {
            neumaier_step_1x4_ps::<false>(
                &mut s,
                &mut c,
                _mm_loadu_ps(chunk.as_ptr()),
                sign_mask128,
            );
        }

        _mm_storeu_ps(sums.as_mut_ptr(), s);
        _mm_storeu_ps(corrs.as_mut_ptr(), c);
    }

    let mut state = BlockedCompensated::from_lanes(sums, corrs);
    for &v in rem {
        state.add(v);
    }
    state.total()
}

/// Bit-identical 2×4-lane AVX-512F compensated `L1` norm (`sum_abs`) over `f64` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn sum_abs_f64(values: &[f64]) -> f64 {
    let (chunks8, rem8) = values.as_chunks::<8>();
    let (chunks4, rem) = rem8.as_chunks::<4>();
    let mut sums = [0.0_f64; 4];
    let mut corrs = [0.0_f64; 4];

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA; clearing bit 63 yields non-negative values.
    unsafe {
        let abs_mask = _mm512_set1_epi64(F64_ABS_MASK);
        let sign_mask256 = _mm256_set1_pd(-0.0);
        let mut s = _mm256_setzero_pd();
        let mut c = _mm256_setzero_pd();

        for chunk in chunks8 {
            let v = _mm512_castsi512_pd(_mm512_and_si512(
                _mm512_castpd_si512(_mm512_loadu_pd(chunk.as_ptr())),
                abs_mask,
            ));
            neumaier_step_2x4_pd::<true>(&mut s, &mut c, v, abs_mask);
        }

        for chunk in chunks4 {
            let v = _mm256_andnot_pd(sign_mask256, _mm256_loadu_pd(chunk.as_ptr()));
            neumaier_step_1x4_pd::<true>(&mut s, &mut c, v, sign_mask256);
        }

        _mm256_storeu_pd(sums.as_mut_ptr(), s);
        _mm256_storeu_pd(corrs.as_mut_ptr(), c);
    }

    let mut state = BlockedCompensated::from_lanes(sums, corrs);
    for &v in rem {
        state.add(f64::from_bits(v.to_bits() & !(1_u64 << 63)));
    }
    state.total()
}

/// Bit-identical 4×4-lane AVX-512F compensated `L1` norm (`sum_abs`) over `f32` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn sum_abs_f32(values: &[f32]) -> f32 {
    let (chunks16, rem16) = values.as_chunks::<16>();
    let (chunks4, rem) = rem16.as_chunks::<4>();
    let mut sums = [0.0_f32; 4];
    let mut corrs = [0.0_f32; 4];

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA; clearing bit 31 yields non-negative values.
    unsafe {
        let abs_mask = _mm512_set1_epi32(F32_ABS_MASK);
        let sign_mask128 = _mm_set1_ps(-0.0);
        let mut s = _mm_setzero_ps();
        let mut c = _mm_setzero_ps();

        for chunk in chunks16 {
            let v = _mm512_castsi512_ps(_mm512_and_si512(
                _mm512_castps_si512(_mm512_loadu_ps(chunk.as_ptr())),
                abs_mask,
            ));
            neumaier_step_4x4_ps::<true>(&mut s, &mut c, v, abs_mask);
        }

        for chunk in chunks4 {
            let v = _mm_andnot_ps(sign_mask128, _mm_loadu_ps(chunk.as_ptr()));
            neumaier_step_1x4_ps::<true>(&mut s, &mut c, v, sign_mask128);
        }

        _mm_storeu_ps(sums.as_mut_ptr(), s);
        _mm_storeu_ps(corrs.as_mut_ptr(), c);
    }

    let mut state = BlockedCompensated::from_lanes(sums, corrs);
    for &v in rem {
        state.add(f32::from_bits(v.to_bits() & !(1_u32 << 31)));
    }
    state.total()
}

/// Bit-identical 2×4-lane AVX-512F compensated Neumaier dot product over `f64` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn dot_blocked_neumaier_f64(left: &[f64], right: &[f64]) -> f64 {
    assert_eq!(left.len(), right.len());

    let (l8, l_rem8) = left.as_chunks::<8>();
    let (r8, r_rem8) = right.as_chunks::<8>();
    let (l4, l_rem) = l_rem8.as_chunks::<4>();
    let (r4, r_rem) = r_rem8.as_chunks::<4>();
    let mut sums = [0.0_f64; 4];
    let mut corrs = [0.0_f64; 4];

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA; chunks hold 8 and 4 `f64` values.
    unsafe {
        let abs_mask = _mm512_set1_epi64(F64_ABS_MASK);
        let sign_mask256 = _mm256_set1_pd(-0.0);
        let mut s = _mm256_setzero_pd();
        let mut c = _mm256_setzero_pd();

        for (a, b) in l8.iter().zip(r8) {
            let prod = _mm512_mul_pd(_mm512_loadu_pd(a.as_ptr()), _mm512_loadu_pd(b.as_ptr()));
            neumaier_step_2x4_pd::<false>(&mut s, &mut c, prod, abs_mask);
        }

        for (a, b) in l4.iter().zip(r4) {
            let prod = _mm256_mul_pd(_mm256_loadu_pd(a.as_ptr()), _mm256_loadu_pd(b.as_ptr()));
            neumaier_step_1x4_pd::<false>(&mut s, &mut c, prod, sign_mask256);
        }

        _mm256_storeu_pd(sums.as_mut_ptr(), s);
        _mm256_storeu_pd(corrs.as_mut_ptr(), c);
    }

    let mut state = BlockedCompensated::from_lanes(sums, corrs);
    for (&a, &b) in l_rem.iter().zip(r_rem) {
        state.add(a * b);
    }
    state.total()
}

/// Bit-identical 4×4-lane AVX-512F compensated Neumaier dot product over `f32` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn dot_blocked_neumaier_f32(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());

    let (l16, l_rem16) = left.as_chunks::<16>();
    let (r16, r_rem16) = right.as_chunks::<16>();
    let (l4, l_rem) = l_rem16.as_chunks::<4>();
    let (r4, r_rem) = r_rem16.as_chunks::<4>();
    let mut sums = [0.0_f32; 4];
    let mut corrs = [0.0_f32; 4];

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA; chunks hold 16 and 4 `f32` values.
    unsafe {
        let abs_mask = _mm512_set1_epi32(F32_ABS_MASK);
        let sign_mask128 = _mm_set1_ps(-0.0);
        let mut s = _mm_setzero_ps();
        let mut c = _mm_setzero_ps();

        for (a, b) in l16.iter().zip(r16) {
            let prod = _mm512_mul_ps(_mm512_loadu_ps(a.as_ptr()), _mm512_loadu_ps(b.as_ptr()));
            neumaier_step_4x4_ps::<false>(&mut s, &mut c, prod, abs_mask);
        }

        for (a, b) in l4.iter().zip(r4) {
            let prod = _mm_mul_ps(_mm_loadu_ps(a.as_ptr()), _mm_loadu_ps(b.as_ptr()));
            neumaier_step_1x4_ps::<false>(&mut s, &mut c, prod, sign_mask128);
        }

        _mm_storeu_ps(sums.as_mut_ptr(), s);
        _mm_storeu_ps(corrs.as_mut_ptr(), c);
    }

    let mut state = BlockedCompensated::from_lanes(sums, corrs);
    for (&a, &b) in l_rem.iter().zip(r_rem) {
        state.add(a * b);
    }
    state.total()
}

// ---------------------------------------------------------------------------
// Overflow/underflow-safe single-pass-optimistic L2 norm
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn reduce_max_epu64(v: __m512i) -> u64 {
    let v4 = _mm512_max_epu64(v, _mm512_alignr_epi64::<4>(v, v));
    let v2 = _mm512_max_epu64(v4, _mm512_alignr_epi64::<2>(v4, v4));
    let v1 = _mm512_max_epu64(v2, _mm512_alignr_epi64::<1>(v2, v2));
    _mm_cvtsi128_si64(_mm512_castsi512_si128(v1)) as u64
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn reduce_max_epu32(v: __m512i) -> u32 {
    let lo = _mm512_castsi512_si256(v);
    let hi = _mm512_extracti64x4_epi64::<1>(v);
    let v8 = _mm256_max_epu32(lo, hi);
    let v4 = _mm_max_epu32(
        _mm256_castsi256_si128(v8),
        _mm256_extracti128_si256::<1>(v8),
    );
    let v2 = _mm_max_epu32(v4, _mm_srli_si128::<8>(v4));
    let v1 = _mm_max_epu32(v2, _mm_srli_si128::<4>(v2));
    _mm_cvtsi128_si32(v1) as u32
}

#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn sum_sq_scaled_f64(values: &[f64], scale: f64) -> f64 {
    let (chunks8, rem8) = values.as_chunks::<8>();
    let (chunks4, rem) = rem8.as_chunks::<4>();
    let mut sums = [0.0_f64; 4];
    let mut corrs = [0.0_f64; 4];

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA; scaled squares are non-negative.
    unsafe {
        let abs_mask = _mm512_set1_epi64(F64_ABS_MASK);
        let sign_mask256 = _mm256_set1_pd(-0.0);
        let vs512 = _mm512_set1_pd(scale);
        let vs256 = _mm256_set1_pd(scale);
        let mut s = _mm256_setzero_pd();
        let mut c = _mm256_setzero_pd();

        for chunk in chunks8 {
            let scaled = _mm512_mul_pd(_mm512_loadu_pd(chunk.as_ptr()), vs512);
            neumaier_step_2x4_pd::<true>(&mut s, &mut c, _mm512_mul_pd(scaled, scaled), abs_mask);
        }

        for chunk in chunks4 {
            let scaled = _mm256_mul_pd(_mm256_loadu_pd(chunk.as_ptr()), vs256);
            neumaier_step_1x4_pd::<true>(
                &mut s,
                &mut c,
                _mm256_mul_pd(scaled, scaled),
                sign_mask256,
            );
        }

        _mm256_storeu_pd(sums.as_mut_ptr(), s);
        _mm256_storeu_pd(corrs.as_mut_ptr(), c);
    }

    let mut state = BlockedCompensated::from_lanes(sums, corrs);
    for &v in rem {
        let sv = v * scale;
        state.add(sv * sv);
    }
    state.total()
}

#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn sum_sq_scaled_f32(values: &[f32], scale: f32) -> f32 {
    let (chunks16, rem16) = values.as_chunks::<16>();
    let (chunks4, rem) = rem16.as_chunks::<4>();
    let mut sums = [0.0_f32; 4];
    let mut corrs = [0.0_f32; 4];

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA; scaled squares are non-negative.
    unsafe {
        let abs_mask = _mm512_set1_epi32(F32_ABS_MASK);
        let sign_mask128 = _mm_set1_ps(-0.0);
        let vs512 = _mm512_set1_ps(scale);
        let vs128 = _mm_set1_ps(scale);
        let mut s = _mm_setzero_ps();
        let mut c = _mm_setzero_ps();

        for chunk in chunks16 {
            let scaled = _mm512_mul_ps(_mm512_loadu_ps(chunk.as_ptr()), vs512);
            neumaier_step_4x4_ps::<true>(&mut s, &mut c, _mm512_mul_ps(scaled, scaled), abs_mask);
        }

        for chunk in chunks4 {
            let scaled = _mm_mul_ps(_mm_loadu_ps(chunk.as_ptr()), vs128);
            neumaier_step_1x4_ps::<true>(&mut s, &mut c, _mm_mul_ps(scaled, scaled), sign_mask128);
        }

        _mm_storeu_ps(sums.as_mut_ptr(), s);
        _mm_storeu_ps(corrs.as_mut_ptr(), c);
    }

    let mut state = BlockedCompensated::from_lanes(sums, corrs);
    for &v in rem {
        let sv = v * scale;
        state.add(sv * sv);
    }
    state.total()
}

/// Bit-identical overflow/underflow-safe AVX-512F Euclidean (`L2`) norm over `f64` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn norm_l2_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }

    let (chunks8, rem8) = values.as_chunks::<8>();
    let (chunks4, rem) = rem8.as_chunks::<4>();
    let mut sums = [0.0_f64; 4];
    let mut corrs = [0.0_f64; 4];
    let mut max_abs_bits: u64;

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA.
    // Fuses unsigned-magnitude tracking (`abs_bits`) with unscaled `sum_sq` in a single pass.
    // Because IEEE-754 `abs_bits` orders `finite < +inf < NaN`, `max_abs_bits` simultaneously
    // detects NaN (`> EXP_MASK`), ±inf (`== EXP_MASK`), all-zero (`== 0`), and extreme scaling
    // bands (`peak > HI_THRESH` or `peak < LO_THRESH`), falling back to scaled resummation
    // only when required while staying bit-identical to `portable::norm_l2_f64`.
    unsafe {
        let abs_mask = _mm512_set1_epi64(F64_ABS_MASK);
        let sign_mask256 = _mm256_set1_pd(-0.0);
        let mut vmax_u = _mm512_setzero_si512();
        let mut s = _mm256_setzero_pd();
        let mut c = _mm256_setzero_pd();

        for chunk in chunks8 {
            let v = _mm512_loadu_pd(chunk.as_ptr());
            let abs_i = _mm512_and_si512(_mm512_castpd_si512(v), abs_mask);
            vmax_u = _mm512_max_epu64(vmax_u, abs_i);
            neumaier_step_2x4_pd::<true>(&mut s, &mut c, _mm512_mul_pd(v, v), abs_mask);
        }

        max_abs_bits = reduce_max_epu64(vmax_u);

        for chunk in chunks4 {
            for &x in chunk {
                max_abs_bits = max_abs_bits.max(x.to_bits() & !(1_u64 << 63));
            }
            let v = _mm256_loadu_pd(chunk.as_ptr());
            neumaier_step_1x4_pd::<true>(&mut s, &mut c, _mm256_mul_pd(v, v), sign_mask256);
        }

        _mm256_storeu_pd(sums.as_mut_ptr(), s);
        _mm256_storeu_pd(corrs.as_mut_ptr(), c);
    }

    let mut state = BlockedCompensated::from_lanes(sums, corrs);
    for &v in rem {
        max_abs_bits = max_abs_bits.max(v.to_bits() & !(1_u64 << 63));
        state.add(v * v);
    }

    if max_abs_bits > F64_EXP_MASK {
        return f64::NAN;
    }
    if max_abs_bits == F64_EXP_MASK {
        return f64::INFINITY;
    }
    if max_abs_bits == 0 {
        return 0.0;
    }

    let peak = f64::from_bits(max_abs_bits);
    if peak > F64_HI_THRESH {
        // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA.
        F64_HI_INV_SCALE * unsafe { sum_sq_scaled_f64(values, F64_HI_SCALE) }.sqrt()
    } else if peak < F64_LO_THRESH {
        // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA.
        F64_LO_INV_SCALE * unsafe { sum_sq_scaled_f64(values, F64_LO_SCALE) }.sqrt()
    } else {
        state.total().sqrt()
    }
}

/// Bit-identical overflow/underflow-safe AVX-512F Euclidean (`L2`) norm over `f32` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn norm_l2_f32(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }

    let (chunks16, rem16) = values.as_chunks::<16>();
    let (chunks4, rem) = rem16.as_chunks::<4>();
    let mut sums = [0.0_f32; 4];
    let mut corrs = [0.0_f32; 4];
    let mut max_abs_bits: u32;

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA; see `norm_l2_f64` proof above.
    unsafe {
        let abs_mask = _mm512_set1_epi32(F32_ABS_MASK);
        let sign_mask128 = _mm_set1_ps(-0.0);
        let mut vmax_u = _mm512_setzero_si512();
        let mut s = _mm_setzero_ps();
        let mut c = _mm_setzero_ps();

        for chunk in chunks16 {
            let v = _mm512_loadu_ps(chunk.as_ptr());
            let abs_i = _mm512_and_si512(_mm512_castps_si512(v), abs_mask);
            vmax_u = _mm512_max_epu32(vmax_u, abs_i);
            neumaier_step_4x4_ps::<true>(&mut s, &mut c, _mm512_mul_ps(v, v), abs_mask);
        }

        max_abs_bits = reduce_max_epu32(vmax_u);

        for chunk in chunks4 {
            for &x in chunk {
                max_abs_bits = max_abs_bits.max(x.to_bits() & !(1_u32 << 31));
            }
            let v = _mm_loadu_ps(chunk.as_ptr());
            neumaier_step_1x4_ps::<true>(&mut s, &mut c, _mm_mul_ps(v, v), sign_mask128);
        }

        _mm_storeu_ps(sums.as_mut_ptr(), s);
        _mm_storeu_ps(corrs.as_mut_ptr(), c);
    }

    let mut state = BlockedCompensated::from_lanes(sums, corrs);
    for &v in rem {
        max_abs_bits = max_abs_bits.max(v.to_bits() & !(1_u32 << 31));
        state.add(v * v);
    }

    if max_abs_bits > F32_EXP_MASK {
        return f32::NAN;
    }
    if max_abs_bits == F32_EXP_MASK {
        return f32::INFINITY;
    }
    if max_abs_bits == 0 {
        return 0.0;
    }

    let peak = f32::from_bits(max_abs_bits);
    if peak > F32_HI_THRESH {
        // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA.
        F32_HI_INV_SCALE * unsafe { sum_sq_scaled_f32(values, F32_HI_SCALE) }.sqrt()
    } else if peak < F32_LO_THRESH {
        // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA.
        F32_LO_INV_SCALE * unsafe { sum_sq_scaled_f32(values, F32_LO_SCALE) }.sqrt()
    } else {
        state.total().sqrt()
    }
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn dot2_step_zmm_pd(p: &mut __m512d, s: &mut __m512d, a: __m512d, b: __m512d) {
    let h = _mm512_mul_pd(a, b);
    let r = _mm512_fmsub_pd(a, b, h);
    let np = _mm512_add_pd(*p, h);
    let v = _mm512_sub_pd(np, *p);
    let q = _mm512_add_pd(_mm512_sub_pd(*p, _mm512_sub_pd(np, v)), _mm512_sub_pd(h, v));

    *p = np;
    *s = _mm512_add_pd(*s, _mm512_add_pd(q, r));
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn dot2_step_zmm_ps(p: &mut __m512, s: &mut __m512, a: __m512, b: __m512) {
    let h = _mm512_mul_ps(a, b);
    let r = _mm512_fmsub_ps(a, b, h);
    let np = _mm512_add_ps(*p, h);
    let v = _mm512_sub_ps(np, *p);
    let q = _mm512_add_ps(_mm512_sub_ps(*p, _mm512_sub_ps(np, v)), _mm512_sub_ps(h, v));

    *p = np;
    *s = _mm512_add_ps(*s, _mm512_add_ps(q, r));
}

#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn dot2_f64(left: &[f64], right: &[f64]) -> f64 {
    use broomstick_core::compensated::{two_prod, two_sum};

    assert_eq!(left.len(), right.len());

    if left.len() < 32 {
        // SAFETY: caller guarantees AVX-512F + AVX2 + FMA.
        return unsafe { super::super::x86_64::avx2::dot2_f64(left, right) };
    }

    let (lc, lr) = left.as_chunks::<16>();
    let (rc, rr) = right.as_chunks::<16>();
    let mut ps = [0.0_f64; 16];
    let mut ss = [0.0_f64; 16];

    // SAFETY: caller guarantees AVX-512F; each chunk holds 16 `f64`s.
    unsafe {
        let a0 = _mm512_loadu_pd(lc[0].as_ptr());
        let b0 = _mm512_loadu_pd(rc[0].as_ptr());
        let a1 = _mm512_loadu_pd(lc[0].as_ptr().add(8));
        let b1 = _mm512_loadu_pd(rc[0].as_ptr().add(8));

        let mut p0 = _mm512_mul_pd(a0, b0);
        let mut s0 = _mm512_fmsub_pd(a0, b0, p0);
        let mut p1 = _mm512_mul_pd(a1, b1);
        let mut s1 = _mm512_fmsub_pd(a1, b1, p1);

        for (ac, bc) in lc[1..].iter().zip(&rc[1..]) {
            let pa = ac.as_ptr();
            let pb = bc.as_ptr();

            dot2_step_zmm_pd(&mut p0, &mut s0, _mm512_loadu_pd(pa), _mm512_loadu_pd(pb));
            dot2_step_zmm_pd(
                &mut p1,
                &mut s1,
                _mm512_loadu_pd(pa.add(8)),
                _mm512_loadu_pd(pb.add(8)),
            );
        }

        _mm512_storeu_pd(ps.as_mut_ptr(), p0);
        _mm512_storeu_pd(ps.as_mut_ptr().add(8), p1);
        _mm512_storeu_pd(ss.as_mut_ptr(), s0);
        _mm512_storeu_pd(ss.as_mut_ptr().add(8), s1);
    }

    for k in 0..16 {
        if !ps[k].is_finite() || !ss[k].is_finite() {
            return super::super::portable::dot2_f64(left, right);
        }
    }

    let mut p_acc = ps[0];
    let mut s_acc = ss[0];

    for k in 1..16 {
        let (np, q) = two_sum(p_acc, ps[k]);
        p_acc = np;
        s_acc += q + ss[k];
    }

    for (&x, &y) in lr.iter().zip(rr) {
        let (h, r) = two_prod(x, y);
        let (p_next, q) = two_sum(p_acc, h);

        if p_next.is_finite() {
            s_acc += q + r;
        } else {
            return super::super::portable::dot2_f64(left, right);
        }

        p_acc = p_next;
    }

    if !p_acc.is_finite() || !s_acc.is_finite() {
        return super::super::portable::dot2_f64(left, right);
    }

    p_acc + s_acc
}

#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn dot2_f32(left: &[f32], right: &[f32]) -> f32 {
    use broomstick_core::compensated::{two_prod, two_sum};

    assert_eq!(left.len(), right.len());

    if left.len() < 64 {
        // SAFETY: caller guarantees AVX-512F + AVX2 + FMA.
        return unsafe { super::super::x86_64::avx2::dot2_f32(left, right) };
    }

    let (lc, lr) = left.as_chunks::<32>();
    let (rc, rr) = right.as_chunks::<32>();
    let mut ps = [0.0_f32; 32];
    let mut ss = [0.0_f32; 32];

    // SAFETY: caller guarantees AVX-512F; each chunk holds 32 `f32`s.
    unsafe {
        let a0 = _mm512_loadu_ps(lc[0].as_ptr());
        let b0 = _mm512_loadu_ps(rc[0].as_ptr());
        let a1 = _mm512_loadu_ps(lc[0].as_ptr().add(16));
        let b1 = _mm512_loadu_ps(rc[0].as_ptr().add(16));

        let mut p0 = _mm512_mul_ps(a0, b0);
        let mut s0 = _mm512_fmsub_ps(a0, b0, p0);
        let mut p1 = _mm512_mul_ps(a1, b1);
        let mut s1 = _mm512_fmsub_ps(a1, b1, p1);

        for (ac, bc) in lc[1..].iter().zip(&rc[1..]) {
            let pa = ac.as_ptr();
            let pb = bc.as_ptr();

            dot2_step_zmm_ps(&mut p0, &mut s0, _mm512_loadu_ps(pa), _mm512_loadu_ps(pb));
            dot2_step_zmm_ps(
                &mut p1,
                &mut s1,
                _mm512_loadu_ps(pa.add(16)),
                _mm512_loadu_ps(pb.add(16)),
            );
        }

        _mm512_storeu_ps(ps.as_mut_ptr(), p0);
        _mm512_storeu_ps(ps.as_mut_ptr().add(16), p1);
        _mm512_storeu_ps(ss.as_mut_ptr(), s0);
        _mm512_storeu_ps(ss.as_mut_ptr().add(16), s1);
    }

    for k in 0..32 {
        if !ps[k].is_finite() || !ss[k].is_finite() {
            return super::super::portable::dot2_f32(left, right);
        }
    }

    let mut p_acc = ps[0];
    let mut s_acc = ss[0];

    for k in 1..32 {
        let (np, q) = two_sum(p_acc, ps[k]);
        p_acc = np;
        s_acc += q + ss[k];
    }

    for (&x, &y) in lr.iter().zip(rr) {
        let (h, r) = two_prod(x, y);
        let (p_next, q) = two_sum(p_acc, h);

        if p_next.is_finite() {
            s_acc += q + r;
        } else {
            return super::super::portable::dot2_f32(left, right);
        }

        p_acc = p_next;
    }

    if !p_acc.is_finite() || !s_acc.is_finite() {
        return super::super::portable::dot2_f32(left, right);
    }

    p_acc + s_acc
}

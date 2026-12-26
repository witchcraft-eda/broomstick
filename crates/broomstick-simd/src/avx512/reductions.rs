#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::x86_64::*;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Elementary as _;
use broomstick_sum::lanes::BlockedCompensated;

use super::{all_finite_f32, all_finite_f64};
use crate::{
    F32_HI_INV_SCALE, F32_HI_SCALE, F32_HI_THRESH, F32_LO_INV_SCALE, F32_LO_SCALE, F32_LO_THRESH,
    F64_HI_INV_SCALE, F64_HI_SCALE, F64_HI_THRESH, F64_LO_INV_SCALE, F64_LO_SCALE, F64_LO_THRESH,
    portable,
};

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn min_num_pd512(a: __m512d, b: __m512d, zero: __m512d) -> __m512d {
    let a_nan = _mm512_cmp_pd_mask::<_CMP_UNORD_Q>(a, a);
    let b_nan = _mm512_cmp_pd_mask::<_CMP_UNORD_Q>(b, b);
    let a_lt_b = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(a, b);
    let both_zero =
        _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(a, zero) & _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(b, zero);
    let ord = _mm512_mask_mov_pd(b, a_lt_b, a);
    let neg_zero = _mm512_castsi512_pd(_mm512_or_si512(
        _mm512_castpd_si512(a),
        _mm512_castpd_si512(b),
    ));
    let res = _mm512_mask_mov_pd(ord, both_zero, neg_zero);
    let res = _mm512_mask_mov_pd(res, a_nan, b);

    _mm512_mask_mov_pd(res, b_nan, a)
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn max_num_pd512(a: __m512d, b: __m512d, zero: __m512d) -> __m512d {
    let a_nan = _mm512_cmp_pd_mask::<_CMP_UNORD_Q>(a, a);
    let b_nan = _mm512_cmp_pd_mask::<_CMP_UNORD_Q>(b, b);
    let a_gt_b = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(a, b);
    let both_zero =
        _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(a, zero) & _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(b, zero);
    let ord = _mm512_mask_mov_pd(b, a_gt_b, a);
    let pos_zero = _mm512_castsi512_pd(_mm512_and_si512(
        _mm512_castpd_si512(a),
        _mm512_castpd_si512(b),
    ));
    let res = _mm512_mask_mov_pd(ord, both_zero, pos_zero);
    let res = _mm512_mask_mov_pd(res, a_nan, b);

    _mm512_mask_mov_pd(res, b_nan, a)
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn min_num_ps512(a: __m512, b: __m512, zero: __m512) -> __m512 {
    let a_nan = _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(a, a);
    let b_nan = _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(b, b);
    let a_lt_b = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(a, b);
    let both_zero =
        _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(a, zero) & _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(b, zero);
    let ord = _mm512_mask_mov_ps(b, a_lt_b, a);
    let neg_zero = _mm512_castsi512_ps(_mm512_or_si512(
        _mm512_castps_si512(a),
        _mm512_castps_si512(b),
    ));
    let res = _mm512_mask_mov_ps(ord, both_zero, neg_zero);
    let res = _mm512_mask_mov_ps(res, a_nan, b);

    _mm512_mask_mov_ps(res, b_nan, a)
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn max_num_ps512(a: __m512, b: __m512, zero: __m512) -> __m512 {
    let a_nan = _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(a, a);
    let b_nan = _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(b, b);
    let a_gt_b = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(a, b);
    let both_zero =
        _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(a, zero) & _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(b, zero);
    let ord = _mm512_mask_mov_ps(b, a_gt_b, a);
    let pos_zero = _mm512_castsi512_ps(_mm512_and_si512(
        _mm512_castps_si512(a),
        _mm512_castps_si512(b),
    ));
    let res = _mm512_mask_mov_ps(ord, both_zero, pos_zero);
    let res = _mm512_mask_mov_ps(res, a_nan, b);

    _mm512_mask_mov_ps(res, b_nan, a)
}

/// 8-wide AVX-512F NaN-ignoring, signed-zero-exact `min_max` over `f64` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn min_max_f64(values: &[f64]) -> Option<(f64, f64)> {
    if values.is_empty() {
        return None;
    }

    let (chunks, rem) = values.as_chunks::<8>();
    let mut mins8 = [f64::NAN; 8];
    let mut maxs8 = [f64::NAN; 8];

    // SAFETY: Caller guaranteed AVX-512F; each chunk holds 8 `f64` values.
    unsafe {
        let zero = _mm512_setzero_pd();
        let mut vmin = _mm512_set1_pd(f64::NAN);
        let mut vmax = _mm512_set1_pd(f64::NAN);

        for chunk in chunks {
            let x = _mm512_loadu_pd(chunk.as_ptr());

            vmin = min_num_pd512(vmin, x, zero);
            vmax = max_num_pd512(vmax, x, zero);
        }

        _mm512_storeu_pd(mins8.as_mut_ptr(), vmin);
        _mm512_storeu_pd(maxs8.as_mut_ptr(), vmax);
    }

    let mut mins = [f64::NAN; 4];
    let mut maxs = [f64::NAN; 4];

    for lane in 0..4 {
        mins[lane] = portable::min_num_f64(mins8[lane], mins8[lane + 4]);
        maxs[lane] = portable::max_num_f64(maxs8[lane], maxs8[lane + 4]);
    }

    for (idx, &val) in rem.iter().enumerate() {
        let lane = idx & 3;
        mins[lane] = portable::min_num_f64(mins[lane], val);
        maxs[lane] = portable::max_num_f64(maxs[lane], val);
    }

    let min01 = portable::min_num_f64(mins[0], mins[1]);
    let min23 = portable::min_num_f64(mins[2], mins[3]);
    let max01 = portable::max_num_f64(maxs[0], maxs[1]);
    let max23 = portable::max_num_f64(maxs[2], maxs[3]);

    Some((
        portable::min_num_f64(min01, min23),
        portable::max_num_f64(max01, max23),
    ))
}

/// 16-wide AVX-512F NaN-ignoring, signed-zero-exact `min_max` over `f32` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn min_max_f32(values: &[f32]) -> Option<(f32, f32)> {
    if values.is_empty() {
        return None;
    }

    let (chunks, rem) = values.as_chunks::<16>();
    let mut mins16 = [f32::NAN; 16];
    let mut maxs16 = [f32::NAN; 16];

    // SAFETY: Caller guaranteed AVX-512F; each chunk holds 16 `f32` values.
    unsafe {
        let zero = _mm512_setzero_ps();
        let mut vmin = _mm512_set1_ps(f32::NAN);
        let mut vmax = _mm512_set1_ps(f32::NAN);

        for chunk in chunks {
            let x = _mm512_loadu_ps(chunk.as_ptr());

            vmin = min_num_ps512(vmin, x, zero);
            vmax = max_num_ps512(vmax, x, zero);
        }

        _mm512_storeu_ps(mins16.as_mut_ptr(), vmin);
        _mm512_storeu_ps(maxs16.as_mut_ptr(), vmax);
    }

    let mut mins = [f32::NAN; 4];
    let mut maxs = [f32::NAN; 4];

    for lane in 0..4 {
        let lo_min = portable::min_num_f32(mins16[lane], mins16[lane + 4]);
        let hi_min = portable::min_num_f32(mins16[lane + 8], mins16[lane + 12]);
        let lo_max = portable::max_num_f32(maxs16[lane], maxs16[lane + 4]);
        let hi_max = portable::max_num_f32(maxs16[lane + 8], maxs16[lane + 12]);

        mins[lane] = portable::min_num_f32(lo_min, hi_min);
        maxs[lane] = portable::max_num_f32(lo_max, hi_max);
    }

    for (idx, &val) in rem.iter().enumerate() {
        let lane = idx & 3;
        mins[lane] = portable::min_num_f32(mins[lane], val);
        maxs[lane] = portable::max_num_f32(maxs[lane], val);
    }

    let min01 = portable::min_num_f32(mins[0], mins[1]);
    let min23 = portable::min_num_f32(mins[2], mins[3]);
    let max01 = portable::max_num_f32(maxs[0], maxs[1]);
    let max23 = portable::max_num_f32(maxs[2], maxs[3]);

    Some((
        portable::min_num_f32(min01, min23),
        portable::max_num_f32(max01, max23),
    ))
}

/// 8-wide AVX-512F NaN-ignoring `max_abs` (`L∞` norm) over `f64` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn max_abs_f64(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }

    let (chunks, rem) = values.as_chunks::<8>();
    let mut maxs8 = [f64::NAN; 8];

    // SAFETY: Caller guaranteed AVX-512F; each chunk holds 8 `f64` values.
    unsafe {
        let zero = _mm512_setzero_pd();
        let abs_mask = _mm512_set1_epi64((!(1_u64 << 63)) as i64);
        let mut vmax = _mm512_set1_pd(f64::NAN);

        for chunk in chunks {
            let x = _mm512_loadu_pd(chunk.as_ptr());
            let ax = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(x), abs_mask));

            vmax = max_num_pd512(vmax, ax, zero);
        }

        _mm512_storeu_pd(maxs8.as_mut_ptr(), vmax);
    }

    let mut maxs = [f64::NAN; 4];

    for lane in 0..4 {
        maxs[lane] = portable::max_num_f64(maxs8[lane], maxs8[lane + 4]);
    }

    for (idx, &val) in rem.iter().enumerate() {
        let a = f64::from_bits(val.to_bits() & !(1_u64 << 63));
        maxs[idx & 3] = portable::max_num_f64(maxs[idx & 3], a);
    }

    let max01 = portable::max_num_f64(maxs[0], maxs[1]);
    let max23 = portable::max_num_f64(maxs[2], maxs[3]);

    Some(portable::max_num_f64(max01, max23))
}

/// 16-wide AVX-512F NaN-ignoring `max_abs` (`L∞` norm) over `f32` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn max_abs_f32(values: &[f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }

    let (chunks, rem) = values.as_chunks::<16>();
    let mut maxs16 = [f32::NAN; 16];

    // SAFETY: Caller guaranteed AVX-512F; each chunk holds 16 `f32` values.
    unsafe {
        let zero = _mm512_setzero_ps();
        let abs_mask = _mm512_set1_epi32((!(1_u32 << 31)) as i32);
        let mut vmax = _mm512_set1_ps(f32::NAN);

        for chunk in chunks {
            let x = _mm512_loadu_ps(chunk.as_ptr());
            let ax = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x), abs_mask));

            vmax = max_num_ps512(vmax, ax, zero);
        }

        _mm512_storeu_ps(maxs16.as_mut_ptr(), vmax);
    }

    let mut maxs = [f32::NAN; 4];

    for lane in 0..4 {
        let lo = portable::max_num_f32(maxs16[lane], maxs16[lane + 4]);
        let hi = portable::max_num_f32(maxs16[lane + 8], maxs16[lane + 12]);
        maxs[lane] = portable::max_num_f32(lo, hi);
    }

    for (idx, &val) in rem.iter().enumerate() {
        let a = f32::from_bits(val.to_bits() & !(1_u32 << 31));
        maxs[idx & 3] = portable::max_num_f32(maxs[idx & 3], a);
    }

    let max01 = portable::max_num_f32(maxs[0], maxs[1]);
    let max23 = portable::max_num_f32(maxs[2], maxs[3]);

    Some(portable::max_num_f32(max01, max23))
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn neumaier_step_pd(
    sum: &mut __m256d,
    corr: &mut __m256d,
    val: __m256d,
    sign_mask: __m256d,
    max_finite: __m256d,
    zero: __m256d,
) {
    let next = _mm256_add_pd(*sum, val);
    let abs_sum = _mm256_andnot_pd(sign_mask, *sum);
    let abs_val = _mm256_andnot_pd(sign_mask, val);
    let sum_ge_val = _mm256_cmp_pd::<_CMP_GE_OQ>(abs_sum, abs_val);
    let big = _mm256_blendv_pd(val, *sum, sum_ge_val);
    let small = _mm256_blendv_pd(*sum, val, sum_ge_val);
    let err = _mm256_add_pd(_mm256_sub_pd(big, next), small);
    let abs_next = _mm256_andnot_pd(sign_mask, next);
    let is_finite = _mm256_cmp_pd::<_CMP_LE_OQ>(abs_next, max_finite);

    *corr = _mm256_blendv_pd(zero, _mm256_add_pd(*corr, err), is_finite);
    *sum = next;
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn neumaier_step_ps(
    sum: &mut __m128,
    corr: &mut __m128,
    val: __m128,
    sign_mask: __m128,
    max_finite: __m128,
    zero: __m128,
) {
    let next = _mm_add_ps(*sum, val);
    let abs_sum = _mm_andnot_ps(sign_mask, *sum);
    let abs_val = _mm_andnot_ps(sign_mask, val);
    let sum_ge_val = _mm_cmp_ps::<_CMP_GE_OQ>(abs_sum, abs_val);
    let big = _mm_blendv_ps(val, *sum, sum_ge_val);
    let small = _mm_blendv_ps(*sum, val, sum_ge_val);
    let err = _mm_add_ps(_mm_sub_ps(big, next), small);
    let abs_next = _mm_andnot_ps(sign_mask, next);
    let is_finite = _mm_cmp_ps::<_CMP_LE_OQ>(abs_next, max_finite);

    *corr = _mm_blendv_ps(zero, _mm_add_ps(*corr, err), is_finite);
    *sum = next;
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn neumaier_step_pd_pair(
    sum: &mut __m256d,
    corr: &mut __m256d,
    wide: __m512d,
    sign_mask: __m256d,
    max_finite: __m256d,
    zero: __m256d,
) {
    let lo = _mm512_castpd512_pd256(wide);
    let hi = _mm512_extractf64x4_pd::<1>(wide);

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA; feed low then high 4-lane half.
    unsafe {
        neumaier_step_pd(sum, corr, lo, sign_mask, max_finite, zero);
        neumaier_step_pd(sum, corr, hi, sign_mask, max_finite, zero);
    }
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn neumaier_step_ps_quad(
    sum: &mut __m128,
    corr: &mut __m128,
    wide: __m512,
    sign_mask: __m128,
    max_finite: __m128,
    zero: __m128,
) {
    let q0 = _mm512_castps512_ps128(wide);
    let q1 = _mm512_extractf32x4_ps::<1>(wide);
    let q2 = _mm512_extractf32x4_ps::<2>(wide);
    let q3 = _mm512_extractf32x4_ps::<3>(wide);

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA; feed 4-lane quarters in exact order.
    unsafe {
        neumaier_step_ps(sum, corr, q0, sign_mask, max_finite, zero);
        neumaier_step_ps(sum, corr, q1, sign_mask, max_finite, zero);
        neumaier_step_ps(sum, corr, q2, sign_mask, max_finite, zero);
        neumaier_step_ps(sum, corr, q3, sign_mask, max_finite, zero);
    }
}

/// Bit-identical 2×4-lane AVX-512F compensated Neumaier sum over `f64` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn sum_blocked_neumaier_f64(values: &[f64]) -> f64 {
    let (chunks8, tail) = values.as_chunks::<8>();
    let (chunks4, rem) = tail.as_chunks::<4>();
    let mut sums = [0.0_f64; 4];
    let mut corrs = [0.0_f64; 4];

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA.
    unsafe {
        let zero = _mm256_setzero_pd();
        let sign_mask = _mm256_set1_pd(-0.0);
        let max_fin = _mm256_set1_pd(f64::MAX);
        let mut s = zero;
        let mut c = zero;

        for chunk in chunks8 {
            let wide = _mm512_loadu_pd(chunk.as_ptr());
            neumaier_step_pd_pair(&mut s, &mut c, wide, sign_mask, max_fin, zero);
        }

        for chunk in chunks4 {
            neumaier_step_pd(
                &mut s,
                &mut c,
                _mm256_loadu_pd(chunk.as_ptr()),
                sign_mask,
                max_fin,
                zero,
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
    let (chunks16, tail) = values.as_chunks::<16>();
    let (chunks4, rem) = tail.as_chunks::<4>();
    let mut sums = [0.0_f32; 4];
    let mut corrs = [0.0_f32; 4];

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA.
    unsafe {
        let zero = _mm_setzero_ps();
        let sign_mask = _mm_set1_ps(-0.0);
        let max_fin = _mm_set1_ps(f32::MAX);
        let mut s = zero;
        let mut c = zero;

        for chunk in chunks16 {
            let wide = _mm512_loadu_ps(chunk.as_ptr());
            neumaier_step_ps_quad(&mut s, &mut c, wide, sign_mask, max_fin, zero);
        }

        for chunk in chunks4 {
            neumaier_step_ps(
                &mut s,
                &mut c,
                _mm_loadu_ps(chunk.as_ptr()),
                sign_mask,
                max_fin,
                zero,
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
    let (chunks8, tail) = values.as_chunks::<8>();
    let (chunks4, rem) = tail.as_chunks::<4>();
    let mut sums = [0.0_f64; 4];
    let mut corrs = [0.0_f64; 4];

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA.
    unsafe {
        let zero = _mm256_setzero_pd();
        let sign_mask = _mm256_set1_pd(-0.0);
        let max_fin = _mm256_set1_pd(f64::MAX);
        let abs_mask = _mm512_set1_epi64((!(1_u64 << 63)) as i64);
        let mut s = zero;
        let mut c = zero;

        for chunk in chunks8 {
            let wide = _mm512_loadu_pd(chunk.as_ptr());
            let abs_wide =
                _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(wide), abs_mask));

            neumaier_step_pd_pair(&mut s, &mut c, abs_wide, sign_mask, max_fin, zero);
        }

        for chunk in chunks4 {
            let v = _mm256_andnot_pd(sign_mask, _mm256_loadu_pd(chunk.as_ptr()));
            neumaier_step_pd(&mut s, &mut c, v, sign_mask, max_fin, zero);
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
    let (chunks16, tail) = values.as_chunks::<16>();
    let (chunks4, rem) = tail.as_chunks::<4>();
    let mut sums = [0.0_f32; 4];
    let mut corrs = [0.0_f32; 4];

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA.
    unsafe {
        let zero = _mm_setzero_ps();
        let sign_mask = _mm_set1_ps(-0.0);
        let max_fin = _mm_set1_ps(f32::MAX);
        let abs_mask = _mm512_set1_epi32((!(1_u32 << 31)) as i32);
        let mut s = zero;
        let mut c = zero;

        for chunk in chunks16 {
            let wide = _mm512_loadu_ps(chunk.as_ptr());
            let abs_wide =
                _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(wide), abs_mask));

            neumaier_step_ps_quad(&mut s, &mut c, abs_wide, sign_mask, max_fin, zero);
        }

        for chunk in chunks4 {
            let v = _mm_andnot_ps(sign_mask, _mm_loadu_ps(chunk.as_ptr()));
            neumaier_step_ps(&mut s, &mut c, v, sign_mask, max_fin, zero);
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

    let (l8, l_tail) = left.as_chunks::<8>();
    let (r8, r_tail) = right.as_chunks::<8>();
    let (l4, l_rem) = l_tail.as_chunks::<4>();
    let (r4, r_rem) = r_tail.as_chunks::<4>();
    let mut sums = [0.0_f64; 4];
    let mut corrs = [0.0_f64; 4];

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA.
    unsafe {
        let zero = _mm256_setzero_pd();
        let sign_mask = _mm256_set1_pd(-0.0);
        let max_fin = _mm256_set1_pd(f64::MAX);
        let mut s = zero;
        let mut c = zero;

        for (a, b) in l8.iter().zip(r8) {
            let prod = _mm512_mul_pd(_mm512_loadu_pd(a.as_ptr()), _mm512_loadu_pd(b.as_ptr()));
            neumaier_step_pd_pair(&mut s, &mut c, prod, sign_mask, max_fin, zero);
        }

        for (a, b) in l4.iter().zip(r4) {
            let prod = _mm256_mul_pd(_mm256_loadu_pd(a.as_ptr()), _mm256_loadu_pd(b.as_ptr()));
            neumaier_step_pd(&mut s, &mut c, prod, sign_mask, max_fin, zero);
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

    let (l16, l_tail) = left.as_chunks::<16>();
    let (r16, r_tail) = right.as_chunks::<16>();
    let (l4, l_rem) = l_tail.as_chunks::<4>();
    let (r4, r_rem) = r_tail.as_chunks::<4>();
    let mut sums = [0.0_f32; 4];
    let mut corrs = [0.0_f32; 4];

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA.
    unsafe {
        let zero = _mm_setzero_ps();
        let sign_mask = _mm_set1_ps(-0.0);
        let max_fin = _mm_set1_ps(f32::MAX);
        let mut s = zero;
        let mut c = zero;

        for (a, b) in l16.iter().zip(r16) {
            let prod = _mm512_mul_ps(_mm512_loadu_ps(a.as_ptr()), _mm512_loadu_ps(b.as_ptr()));
            neumaier_step_ps_quad(&mut s, &mut c, prod, sign_mask, max_fin, zero);
        }

        for (a, b) in l4.iter().zip(r4) {
            let prod = _mm_mul_ps(_mm_loadu_ps(a.as_ptr()), _mm_loadu_ps(b.as_ptr()));
            neumaier_step_ps(&mut s, &mut c, prod, sign_mask, max_fin, zero);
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

#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn sum_sq_scaled_f64(values: &[f64], scale: f64) -> f64 {
    let (chunks8, tail) = values.as_chunks::<8>();
    let (chunks4, rem) = tail.as_chunks::<4>();
    let mut sums = [0.0_f64; 4];
    let mut corrs = [0.0_f64; 4];

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA.
    unsafe {
        let zero = _mm256_setzero_pd();
        let sign_mask = _mm256_set1_pd(-0.0);
        let max_fin = _mm256_set1_pd(f64::MAX);
        let mut s = zero;
        let mut c = zero;

        if scale == 1.0 {
            for chunk in chunks8 {
                let v = _mm512_loadu_pd(chunk.as_ptr());
                neumaier_step_pd_pair(
                    &mut s,
                    &mut c,
                    _mm512_mul_pd(v, v),
                    sign_mask,
                    max_fin,
                    zero,
                );
            }

            for chunk in chunks4 {
                let v = _mm256_loadu_pd(chunk.as_ptr());
                neumaier_step_pd(
                    &mut s,
                    &mut c,
                    _mm256_mul_pd(v, v),
                    sign_mask,
                    max_fin,
                    zero,
                );
            }
        } else {
            let vs512 = _mm512_set1_pd(scale);
            let vs256 = _mm256_set1_pd(scale);

            for chunk in chunks8 {
                let v = _mm512_mul_pd(_mm512_loadu_pd(chunk.as_ptr()), vs512);
                neumaier_step_pd_pair(
                    &mut s,
                    &mut c,
                    _mm512_mul_pd(v, v),
                    sign_mask,
                    max_fin,
                    zero,
                );
            }

            for chunk in chunks4 {
                let v = _mm256_mul_pd(_mm256_loadu_pd(chunk.as_ptr()), vs256);
                neumaier_step_pd(
                    &mut s,
                    &mut c,
                    _mm256_mul_pd(v, v),
                    sign_mask,
                    max_fin,
                    zero,
                );
            }
        }

        _mm256_storeu_pd(sums.as_mut_ptr(), s);
        _mm256_storeu_pd(corrs.as_mut_ptr(), c);
    }

    let mut state = BlockedCompensated::from_lanes(sums, corrs);

    if scale == 1.0 {
        for &v in rem {
            state.add(v * v);
        }
    } else {
        for &v in rem {
            let scaled = v * scale;
            state.add(scaled * scaled);
        }
    }

    state.total()
}

#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn sum_sq_scaled_f32(values: &[f32], scale: f32) -> f32 {
    let (chunks16, tail) = values.as_chunks::<16>();
    let (chunks4, rem) = tail.as_chunks::<4>();
    let mut sums = [0.0_f32; 4];
    let mut corrs = [0.0_f32; 4];

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA.
    unsafe {
        let zero = _mm_setzero_ps();
        let sign_mask = _mm_set1_ps(-0.0);
        let max_fin = _mm_set1_ps(f32::MAX);
        let mut s = zero;
        let mut c = zero;

        if scale == 1.0 {
            for chunk in chunks16 {
                let v = _mm512_loadu_ps(chunk.as_ptr());
                neumaier_step_ps_quad(
                    &mut s,
                    &mut c,
                    _mm512_mul_ps(v, v),
                    sign_mask,
                    max_fin,
                    zero,
                );
            }

            for chunk in chunks4 {
                let v = _mm_loadu_ps(chunk.as_ptr());
                neumaier_step_ps(&mut s, &mut c, _mm_mul_ps(v, v), sign_mask, max_fin, zero);
            }
        } else {
            let vs512 = _mm512_set1_ps(scale);
            let vs128 = _mm_set1_ps(scale);

            for chunk in chunks16 {
                let v = _mm512_mul_ps(_mm512_loadu_ps(chunk.as_ptr()), vs512);
                neumaier_step_ps_quad(
                    &mut s,
                    &mut c,
                    _mm512_mul_ps(v, v),
                    sign_mask,
                    max_fin,
                    zero,
                );
            }

            for chunk in chunks4 {
                let v = _mm_mul_ps(_mm_loadu_ps(chunk.as_ptr()), vs128);
                neumaier_step_ps(&mut s, &mut c, _mm_mul_ps(v, v), sign_mask, max_fin, zero);
            }
        }

        _mm_storeu_ps(sums.as_mut_ptr(), s);
        _mm_storeu_ps(corrs.as_mut_ptr(), c);
    }

    let mut state = BlockedCompensated::from_lanes(sums, corrs);

    if scale == 1.0 {
        for &v in rem {
            state.add(v * v);
        }
    } else {
        for &v in rem {
            let scaled = v * scale;
            state.add(scaled * scaled);
        }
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

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA.
    unsafe {
        if !all_finite_f64(values) {
            return if values.iter().any(|v| v.is_nan()) {
                f64::NAN
            } else {
                f64::INFINITY
            };
        }

        let peak = max_abs_f64(values).unwrap_or(0.0);

        if peak == 0.0 {
            return 0.0;
        }

        let (scale, inv_scale) = if peak > F64_HI_THRESH {
            (F64_HI_SCALE, F64_HI_INV_SCALE)
        } else if peak < F64_LO_THRESH {
            (F64_LO_SCALE, F64_LO_INV_SCALE)
        } else {
            (1.0, 1.0)
        };

        inv_scale * sum_sq_scaled_f64(values, scale).sqrt()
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

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA.
    unsafe {
        if !all_finite_f32(values) {
            return if values.iter().any(|v| v.is_nan()) {
                f32::NAN
            } else {
                f32::INFINITY
            };
        }

        let peak = max_abs_f32(values).unwrap_or(0.0);

        if peak == 0.0 {
            return 0.0;
        }

        let (scale, inv_scale) = if peak > F32_HI_THRESH {
            (F32_HI_SCALE, F32_HI_INV_SCALE)
        } else if peak < F32_LO_THRESH {
            (F32_LO_SCALE, F32_LO_INV_SCALE)
        } else {
            (1.0, 1.0)
        };

        inv_scale * sum_sq_scaled_f32(values, scale).sqrt()
    }
}

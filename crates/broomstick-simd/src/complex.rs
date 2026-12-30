//! Interleaved (`&[[F; 2]]`) and split (`re: &[F], im: &[F]`) complex SIMD primitives:
//! `zaxpy`, `zdotc`, `zdotu`, `zmul`, `znorm_l2` (`f64`) and `caxpy`, `cdotc`, `cdotu`,
//! `cmul`, `cnorm_l2` (`f32`).
//!
//! Accelerated with ARM64 NEON (`vld2q`/`vst2q` de-interleaving + hardware FMA) and
//! `x86_64` AVX2+FMA, with zero heap allocations and `#![no_std]` compatibility.
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Arithmetic as _;

use crate::LengthMismatch;

/// Complex double-precision `y[i] += alpha * x[i]` on interleaved `[re, im]` slices.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `y` if `x.len() != y.len()`.
pub fn zaxpy_into(
    alpha: [f64; 2],
    x: &[[f64; 2]],
    y: &mut [[f64; 2]],
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(x.len(), y.len())?;

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        neon_complex::zaxpy(alpha, x, y);
        return Ok(());
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if crate::x86_64::has_avx2_fma() {
            // SAFETY: runtime/compile-time checked AVX2+FMA.
            unsafe { avx2_complex::zaxpy(alpha, x, y) };
            return Ok(());
        }
    }

    #[allow(unreachable_code)]
    {
        let (ar, ai) = (alpha[0], alpha[1]);

        for (&[xr, xi], [yr, yi]) in x.iter().zip(y.iter_mut()) {
            *yr = ar.mul_add(xr, (-ai).mul_add(xi, *yr));
            *yi = ar.mul_add(xi, ai.mul_add(xr, *yi));
        }

        Ok(())
    }
}

/// Complex double-precision `y += alpha * x` on split `(re, im)` slices.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying outputs if any slice length differs.
pub fn zaxpy_split_into(
    alpha: [f64; 2],
    xr: &[f64],
    xi: &[f64],
    yr: &mut [f64],
    yi: &mut [f64],
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(xr.len(), xi.len())?;
    LengthMismatch::check(xr.len(), yr.len())?;
    LengthMismatch::check(xr.len(), yi.len())?;

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        neon_complex::zaxpy_split(alpha, xr, xi, yr, yi);
        return Ok(());
    }

    #[allow(unreachable_code)]
    {
        let (ar, ai) = (alpha[0], alpha[1]);

        for (((&r, &i), or), oi) in xr.iter().zip(xi).zip(yr.iter_mut()).zip(yi.iter_mut()) {
            *or = ar.mul_add(r, (-ai).mul_add(i, *or));
            *oi = ar.mul_add(i, ai.mul_add(r, *oi));
        }

        Ok(())
    }
}

/// Complex double-precision Hermitian inner product `sum_i conj(x[i]) * y[i]` (BLAS `zdotc`).
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `x.len() != y.len()`.
pub fn zdotc(x: &[[f64; 2]], y: &[[f64; 2]]) -> Result<[f64; 2], LengthMismatch> {
    LengthMismatch::check(x.len(), y.len())?;

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        return Ok(neon_complex::zdot::<true>(x, y));
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if crate::x86_64::has_avx2_fma() {
            // SAFETY: runtime/compile-time checked AVX2+FMA.
            return Ok(unsafe { avx2_complex::zdot::<true>(x, y) });
        }
    }

    #[allow(unreachable_code)]
    Ok(scalar_zdot::<true>(x, y))
}

/// Complex double-precision Hermitian inner product on split `(re, im)` slices.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if any slice length differs.
pub fn zdotc_split(
    xr: &[f64],
    xi: &[f64],
    yr: &[f64],
    yi: &[f64],
) -> Result<[f64; 2], LengthMismatch> {
    LengthMismatch::check(xr.len(), xi.len())?;
    LengthMismatch::check(xr.len(), yr.len())?;
    LengthMismatch::check(xr.len(), yi.len())?;

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        return Ok(neon_complex::zdot_split::<true>(xr, xi, yr, yi));
    }

    #[allow(unreachable_code)]
    Ok(scalar_zdot_split::<true>(xr, xi, yr, yi))
}

/// Complex double-precision unconjugated dot product `sum_i x[i] * y[i]` (BLAS `zdotu`).
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `x.len() != y.len()`.
pub fn zdotu(x: &[[f64; 2]], y: &[[f64; 2]]) -> Result<[f64; 2], LengthMismatch> {
    LengthMismatch::check(x.len(), y.len())?;

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        return Ok(neon_complex::zdot::<false>(x, y));
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if crate::x86_64::has_avx2_fma() {
            // SAFETY: runtime/compile-time checked AVX2+FMA.
            return Ok(unsafe { avx2_complex::zdot::<false>(x, y) });
        }
    }

    #[allow(unreachable_code)]
    Ok(scalar_zdot::<false>(x, y))
}

/// Complex double-precision unconjugated dot product on split `(re, im)` slices.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if any slice length differs.
pub fn zdotu_split(
    xr: &[f64],
    xi: &[f64],
    yr: &[f64],
    yi: &[f64],
) -> Result<[f64; 2], LengthMismatch> {
    LengthMismatch::check(xr.len(), xi.len())?;
    LengthMismatch::check(xr.len(), yr.len())?;
    LengthMismatch::check(xr.len(), yi.len())?;

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        return Ok(neon_complex::zdot_split::<false>(xr, xi, yr, yi));
    }

    #[allow(unreachable_code)]
    Ok(scalar_zdot_split::<false>(xr, xi, yr, yi))
}

/// Complex double-precision elementwise multiplication `dst[i] = a[i] * b[i]`.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if slice lengths differ.
pub fn zmul_into(
    a: &[[f64; 2]],
    b: &[[f64; 2]],
    dst: &mut [[f64; 2]],
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(a.len(), b.len())?;
    LengthMismatch::check(a.len(), dst.len())?;

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        neon_complex::zmul(a, b, dst);
        return Ok(());
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if crate::x86_64::has_avx2_fma() {
            // SAFETY: runtime/compile-time checked AVX2+FMA.
            unsafe { avx2_complex::zmul(a, b, dst) };
            return Ok(());
        }
    }

    #[allow(unreachable_code)]
    {
        for ((&[ar, ai], &[br, bi]), [dr, di]) in a.iter().zip(b).zip(dst.iter_mut()) {
            *dr = ar.mul_add(br, -(ai * bi));
            *di = ar.mul_add(bi, ai * br);
        }

        Ok(())
    }
}

/// Complex double-precision elementwise multiplication on split `(re, im)` slices.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying outputs if any slice length differs.
pub fn zmul_split_into(
    ar: &[f64],
    ai: &[f64],
    br: &[f64],
    bi: &[f64],
    dr: &mut [f64],
    di: &mut [f64],
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(ar.len(), ai.len())?;
    LengthMismatch::check(ar.len(), br.len())?;
    LengthMismatch::check(ar.len(), bi.len())?;
    LengthMismatch::check(ar.len(), dr.len())?;
    LengthMismatch::check(ar.len(), di.len())?;

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        neon_complex::zmul_split(ar, ai, br, bi, dr, di);
        return Ok(());
    }

    #[allow(unreachable_code)]
    {
        for (((((&r1, &i1), &r2), &i2), out_r), out_i) in ar
            .iter()
            .zip(ai)
            .zip(br)
            .zip(bi)
            .zip(dr.iter_mut())
            .zip(di.iter_mut())
        {
            *out_r = r1.mul_add(r2, -(i1 * i2));
            *out_i = r1.mul_add(i2, i1 * r2);
        }

        Ok(())
    }
}

/// Overflow- and underflow-safe complex double-precision Euclidean norm `sqrt(sum |x[i]|^2)`.
#[inline]
#[must_use]
pub fn znorm_l2(x: &[[f64; 2]]) -> f64 {
    crate::norm_l2(x.as_flattened())
}

/// Overflow- and underflow-safe complex double-precision Euclidean norm on split `(re, im)` slices.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `re.len() != im.len()`.
#[inline]
pub fn znorm_l2_split(re: &[f64], im: &[f64]) -> Result<f64, LengthMismatch> {
    LengthMismatch::check(re.len(), im.len())?;

    let nr = crate::norm_l2(re);
    let ni = crate::norm_l2(im);

    Ok(broomstick_core::math::hypot_f64(nr, ni))
}

// ============================================================================
// Single-Precision Complex (`c*`) Primitives
// ============================================================================

/// Complex single-precision `y[i] += alpha * x[i]` on interleaved `[re, im]` slices.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `y` if `x.len() != y.len()`.
pub fn caxpy_into(
    alpha: [f32; 2],
    x: &[[f32; 2]],
    y: &mut [[f32; 2]],
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(x.len(), y.len())?;

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        neon_complex::caxpy(alpha, x, y);
        return Ok(());
    }

    #[allow(unreachable_code)]
    {
        let (ar, ai) = (alpha[0], alpha[1]);

        for (&[xr, xi], [yr, yi]) in x.iter().zip(y.iter_mut()) {
            *yr = ar.mul_add(xr, (-ai).mul_add(xi, *yr));
            *yi = ar.mul_add(xi, ai.mul_add(xr, *yi));
        }

        Ok(())
    }
}

/// Complex single-precision `y += alpha * x` on split `(re, im)` slices.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying outputs if any slice length differs.
pub fn caxpy_split_into(
    alpha: [f32; 2],
    xr: &[f32],
    xi: &[f32],
    yr: &mut [f32],
    yi: &mut [f32],
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(xr.len(), xi.len())?;
    LengthMismatch::check(xr.len(), yr.len())?;
    LengthMismatch::check(xr.len(), yi.len())?;

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        neon_complex::caxpy_split(alpha, xr, xi, yr, yi);
        return Ok(());
    }

    #[allow(unreachable_code)]
    {
        let (ar, ai) = (alpha[0], alpha[1]);

        for (((&r, &i), or), oi) in xr.iter().zip(xi).zip(yr.iter_mut()).zip(yi.iter_mut()) {
            *or = ar.mul_add(r, (-ai).mul_add(i, *or));
            *oi = ar.mul_add(i, ai.mul_add(r, *oi));
        }

        Ok(())
    }
}

/// Complex single-precision Hermitian inner product `sum_i conj(x[i]) * y[i]` (BLAS `cdotc`).
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `x.len() != y.len()`.
pub fn cdotc(x: &[[f32; 2]], y: &[[f32; 2]]) -> Result<[f32; 2], LengthMismatch> {
    LengthMismatch::check(x.len(), y.len())?;

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        return Ok(neon_complex::cdot::<true>(x, y));
    }

    #[allow(unreachable_code)]
    Ok(scalar_cdot::<true>(x, y))
}

/// Complex single-precision Hermitian inner product on split `(re, im)` slices.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if any slice length differs.
pub fn cdotc_split(
    xr: &[f32],
    xi: &[f32],
    yr: &[f32],
    yi: &[f32],
) -> Result<[f32; 2], LengthMismatch> {
    LengthMismatch::check(xr.len(), xi.len())?;
    LengthMismatch::check(xr.len(), yr.len())?;
    LengthMismatch::check(xr.len(), yi.len())?;

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        return Ok(neon_complex::cdot_split::<true>(xr, xi, yr, yi));
    }

    #[allow(unreachable_code)]
    Ok(scalar_cdot_split::<true>(xr, xi, yr, yi))
}

/// Complex single-precision unconjugated dot product `sum_i x[i] * y[i]` (BLAS `cdotu`).
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `x.len() != y.len()`.
pub fn cdotu(x: &[[f32; 2]], y: &[[f32; 2]]) -> Result<[f32; 2], LengthMismatch> {
    LengthMismatch::check(x.len(), y.len())?;

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        return Ok(neon_complex::cdot::<false>(x, y));
    }

    #[allow(unreachable_code)]
    Ok(scalar_cdot::<false>(x, y))
}

/// Complex single-precision unconjugated dot product on split `(re, im)` slices.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if any slice length differs.
pub fn cdotu_split(
    xr: &[f32],
    xi: &[f32],
    yr: &[f32],
    yi: &[f32],
) -> Result<[f32; 2], LengthMismatch> {
    LengthMismatch::check(xr.len(), xi.len())?;
    LengthMismatch::check(xr.len(), yr.len())?;
    LengthMismatch::check(xr.len(), yi.len())?;

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        return Ok(neon_complex::cdot_split::<false>(xr, xi, yr, yi));
    }

    #[allow(unreachable_code)]
    Ok(scalar_cdot_split::<false>(xr, xi, yr, yi))
}

/// Complex single-precision elementwise multiplication `dst[i] = a[i] * b[i]`.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if slice lengths differ.
pub fn cmul_into(
    a: &[[f32; 2]],
    b: &[[f32; 2]],
    dst: &mut [[f32; 2]],
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(a.len(), b.len())?;
    LengthMismatch::check(a.len(), dst.len())?;

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        neon_complex::cmul(a, b, dst);
        return Ok(());
    }

    #[allow(unreachable_code)]
    {
        for ((&[ar, ai], &[br, bi]), [dr, di]) in a.iter().zip(b).zip(dst.iter_mut()) {
            *dr = ar.mul_add(br, -(ai * bi));
            *di = ar.mul_add(bi, ai * br);
        }

        Ok(())
    }
}

/// Complex single-precision elementwise multiplication on split `(re, im)` slices.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying outputs if any slice length differs.
pub fn cmul_split_into(
    ar: &[f32],
    ai: &[f32],
    br: &[f32],
    bi: &[f32],
    dr: &mut [f32],
    di: &mut [f32],
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(ar.len(), ai.len())?;
    LengthMismatch::check(ar.len(), br.len())?;
    LengthMismatch::check(ar.len(), bi.len())?;
    LengthMismatch::check(ar.len(), dr.len())?;
    LengthMismatch::check(ar.len(), di.len())?;

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        neon_complex::cmul_split(ar, ai, br, bi, dr, di);
        return Ok(());
    }

    #[allow(unreachable_code)]
    {
        for (((((&r1, &i1), &r2), &i2), out_r), out_i) in ar
            .iter()
            .zip(ai)
            .zip(br)
            .zip(bi)
            .zip(dr.iter_mut())
            .zip(di.iter_mut())
        {
            *out_r = r1.mul_add(r2, -(i1 * i2));
            *out_i = r1.mul_add(i2, i1 * r2);
        }

        Ok(())
    }
}

/// Overflow- and underflow-safe complex single-precision Euclidean norm `sqrt(sum |x[i]|^2)`.
#[inline]
#[must_use]
pub fn cnorm_l2(x: &[[f32; 2]]) -> f32 {
    crate::norm_l2(x.as_flattened())
}

/// Overflow- and underflow-safe complex single-precision Euclidean norm on split `(re, im)` slices.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `re.len() != im.len()`.
#[inline]
pub fn cnorm_l2_split(re: &[f32], im: &[f32]) -> Result<f32, LengthMismatch> {
    LengthMismatch::check(re.len(), im.len())?;

    let nr = crate::norm_l2(re);
    let ni = crate::norm_l2(im);

    Ok(broomstick_core::math::hypot_f32(nr, ni))
}

#[allow(dead_code)]
fn scalar_zdot<const CONJ: bool>(x: &[[f64; 2]], y: &[[f64; 2]]) -> [f64; 2] {
    let mut re = 0.0_f64;
    let mut im = 0.0_f64;

    for (&[xr, xi], &[yr, yi]) in x.iter().zip(y) {
        if CONJ {
            re = xr.mul_add(yr, xi.mul_add(yi, re));
            im = xr.mul_add(yi, (-xi).mul_add(yr, im));
        } else {
            re = xr.mul_add(yr, (-xi).mul_add(yi, re));
            im = xr.mul_add(yi, xi.mul_add(yr, im));
        }
    }

    [re, im]
}

#[allow(dead_code)]
fn scalar_zdot_split<const CONJ: bool>(xr: &[f64], xi: &[f64], yr: &[f64], yi: &[f64]) -> [f64; 2] {
    let mut re = 0.0_f64;
    let mut im = 0.0_f64;

    for (((&a, &b), &c), &d) in xr.iter().zip(xi).zip(yr).zip(yi) {
        if CONJ {
            re = a.mul_add(c, b.mul_add(d, re));
            im = a.mul_add(d, (-b).mul_add(c, im));
        } else {
            re = a.mul_add(c, (-b).mul_add(d, re));
            im = a.mul_add(d, b.mul_add(c, im));
        }
    }

    [re, im]
}

#[allow(dead_code)]
fn scalar_cdot<const CONJ: bool>(x: &[[f32; 2]], y: &[[f32; 2]]) -> [f32; 2] {
    let mut re = 0.0_f32;
    let mut im = 0.0_f32;

    for (&[xr, xi], &[yr, yi]) in x.iter().zip(y) {
        if CONJ {
            re = xr.mul_add(yr, xi.mul_add(yi, re));
            im = xr.mul_add(yi, (-xi).mul_add(yr, im));
        } else {
            re = xr.mul_add(yr, (-xi).mul_add(yi, re));
            im = xr.mul_add(yi, xi.mul_add(yr, im));
        }
    }

    [re, im]
}

#[allow(dead_code)]
fn scalar_cdot_split<const CONJ: bool>(xr: &[f32], xi: &[f32], yr: &[f32], yi: &[f32]) -> [f32; 2] {
    let mut re = 0.0_f32;
    let mut im = 0.0_f32;

    for (((&a, &b), &c), &d) in xr.iter().zip(xi).zip(yr).zip(yi) {
        if CONJ {
            re = a.mul_add(c, b.mul_add(d, re));
            im = a.mul_add(d, (-b).mul_add(c, im));
        } else {
            re = a.mul_add(c, (-b).mul_add(d, re));
            im = a.mul_add(d, b.mul_add(c, im));
        }
    }

    [re, im]
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod neon_complex {
    use core::arch::aarch64::*;

    #[cfg(not(feature = "std"))]
    #[allow(unused_imports)]
    use broomstick_core::Arithmetic as _;

    #[inline]
    pub(super) fn zaxpy(alpha: [f64; 2], x: &[[f64; 2]], y: &mut [[f64; 2]]) {
        let (xc, xrem) = x.as_chunks::<2>();
        let (yc, yrem) = y.as_chunks_mut::<2>();

        // SAFETY: NEON is mandatory on AArch64; `vld2q_f64` loads 2 complex `[f64; 2]` pairs.
        unsafe {
            let ar = vdupq_n_f64(alpha[0]);
            let ai = vdupq_n_f64(alpha[1]);

            for (xb, yb) in xc.iter().zip(yc) {
                let xv = vld2q_f64(xb.as_ptr().cast::<f64>());
                let yv = vld2q_f64(yb.as_ptr().cast::<f64>());

                let nr = vfmsq_f64(vfmaq_f64(yv.0, ar, xv.0), ai, xv.1);
                let ni = vfmaq_f64(vfmaq_f64(yv.1, ar, xv.1), ai, xv.0);

                vst2q_f64(yb.as_mut_ptr().cast::<f64>(), float64x2x2_t(nr, ni));
            }
        }

        let (ar, ai) = (alpha[0], alpha[1]);

        for (&[xr, xi], [yr, yi]) in xrem.iter().zip(yrem.iter_mut()) {
            *yr = ar.mul_add(xr, (-ai).mul_add(xi, *yr));
            *yi = ar.mul_add(xi, ai.mul_add(xr, *yi));
        }
    }

    #[inline]
    pub(super) fn zaxpy_split(
        alpha: [f64; 2],
        xr: &[f64],
        xi: &[f64],
        yr: &mut [f64],
        yi: &mut [f64],
    ) {
        let (xrc, xrr) = xr.as_chunks::<2>();
        let (xic, xir) = xi.as_chunks::<2>();
        let (yrc, yrr) = yr.as_chunks_mut::<2>();
        let (yic, yir) = yi.as_chunks_mut::<2>();

        // SAFETY: NEON is mandatory on AArch64; each chunk holds 2 `f64`s.
        unsafe {
            let ar = vdupq_n_f64(alpha[0]);
            let ai = vdupq_n_f64(alpha[1]);

            for (((r, i), or), oi) in xrc.iter().zip(xic).zip(yrc).zip(yic) {
                let vr = vld1q_f64(r.as_ptr());
                let vi = vld1q_f64(i.as_ptr());
                let cur_r = vld1q_f64(or.as_ptr());
                let cur_i = vld1q_f64(oi.as_ptr());

                let nr = vfmsq_f64(vfmaq_f64(cur_r, ar, vr), ai, vi);
                let ni = vfmaq_f64(vfmaq_f64(cur_i, ar, vi), ai, vr);

                vst1q_f64(or.as_mut_ptr(), nr);
                vst1q_f64(oi.as_mut_ptr(), ni);
            }
        }

        let (ar, ai) = (alpha[0], alpha[1]);

        for (((&r, &i), or), oi) in xrr.iter().zip(xir).zip(yrr.iter_mut()).zip(yir.iter_mut()) {
            *or = ar.mul_add(r, (-ai).mul_add(i, *or));
            *oi = ar.mul_add(i, ai.mul_add(r, *oi));
        }
    }

    #[inline]
    pub(super) fn zdot<const CONJ: bool>(x: &[[f64; 2]], y: &[[f64; 2]]) -> [f64; 2] {
        let (xc, xrem) = x.as_chunks::<4>();
        let (yc, yrem) = y.as_chunks::<4>();

        // SAFETY: NEON is mandatory on AArch64; each 4-complex chunk holds 2 `vld2q_f64` loads.
        let (mut re, mut im) = unsafe {
            let mut r0 = vdupq_n_f64(0.0);
            let mut i0 = vdupq_n_f64(0.0);
            let mut r1 = vdupq_n_f64(0.0);
            let mut i1 = vdupq_n_f64(0.0);

            for (xb, yb) in xc.iter().zip(yc) {
                let px = xb.as_ptr().cast::<f64>();
                let py = yb.as_ptr().cast::<f64>();

                let xa = vld2q_f64(px);
                let ya = vld2q_f64(py);
                let xb2 = vld2q_f64(px.add(4));
                let yb2 = vld2q_f64(py.add(4));

                if CONJ {
                    r0 = vfmaq_f64(vfmaq_f64(r0, xa.0, ya.0), xa.1, ya.1);
                    i0 = vfmsq_f64(vfmaq_f64(i0, xa.0, ya.1), xa.1, ya.0);
                    r1 = vfmaq_f64(vfmaq_f64(r1, xb2.0, yb2.0), xb2.1, yb2.1);
                    i1 = vfmsq_f64(vfmaq_f64(i1, xb2.0, yb2.1), xb2.1, yb2.0);
                } else {
                    r0 = vfmsq_f64(vfmaq_f64(r0, xa.0, ya.0), xa.1, ya.1);
                    i0 = vfmaq_f64(vfmaq_f64(i0, xa.0, ya.1), xa.1, ya.0);
                    r1 = vfmsq_f64(vfmaq_f64(r1, xb2.0, yb2.0), xb2.1, yb2.1);
                    i1 = vfmaq_f64(vfmaq_f64(i1, xb2.0, yb2.1), xb2.1, yb2.0);
                }
            }

            let rs = vaddq_f64(r0, r1);
            let is = vaddq_f64(i0, i1);
            (vaddvq_f64(rs), vaddvq_f64(is))
        };

        for (&[xr, xi], &[yr, yi]) in xrem.iter().zip(yrem) {
            if CONJ {
                re = xr.mul_add(yr, xi.mul_add(yi, re));
                im = xr.mul_add(yi, (-xi).mul_add(yr, im));
            } else {
                re = xr.mul_add(yr, (-xi).mul_add(yi, re));
                im = xr.mul_add(yi, xi.mul_add(yr, im));
            }
        }

        [re, im]
    }

    #[inline]
    pub(super) fn zdot_split<const CONJ: bool>(
        xr: &[f64],
        xi: &[f64],
        yr: &[f64],
        yi: &[f64],
    ) -> [f64; 2] {
        let (xrc, xrr) = xr.as_chunks::<4>();
        let (xic, xir) = xi.as_chunks::<4>();
        let (yrc, yrr) = yr.as_chunks::<4>();
        let (yic, yir) = yi.as_chunks::<4>();

        // SAFETY: NEON is mandatory on AArch64; each chunk holds 4 `f64`s.
        let (mut re, mut im) = unsafe {
            let mut r0 = vdupq_n_f64(0.0);
            let mut i0 = vdupq_n_f64(0.0);
            let mut r1 = vdupq_n_f64(0.0);
            let mut i1 = vdupq_n_f64(0.0);

            for (((a, b), c), d) in xrc.iter().zip(xic).zip(yrc).zip(yic) {
                let ar0 = vld1q_f64(a.as_ptr());
                let ai0 = vld1q_f64(b.as_ptr());
                let br0 = vld1q_f64(c.as_ptr());
                let bi0 = vld1q_f64(d.as_ptr());

                let ar1 = vld1q_f64(a.as_ptr().add(2));
                let ai1 = vld1q_f64(b.as_ptr().add(2));
                let br1 = vld1q_f64(c.as_ptr().add(2));
                let bi1 = vld1q_f64(d.as_ptr().add(2));

                if CONJ {
                    r0 = vfmaq_f64(vfmaq_f64(r0, ar0, br0), ai0, bi0);
                    i0 = vfmsq_f64(vfmaq_f64(i0, ar0, bi0), ai0, br0);
                    r1 = vfmaq_f64(vfmaq_f64(r1, ar1, br1), ai1, bi1);
                    i1 = vfmsq_f64(vfmaq_f64(i1, ar1, bi1), ai1, br1);
                } else {
                    r0 = vfmsq_f64(vfmaq_f64(r0, ar0, br0), ai0, bi0);
                    i0 = vfmaq_f64(vfmaq_f64(i0, ar0, bi0), ai0, br0);
                    r1 = vfmsq_f64(vfmaq_f64(r1, ar1, br1), ai1, bi1);
                    i1 = vfmaq_f64(vfmaq_f64(i1, ar1, bi1), ai1, br1);
                }
            }

            (vaddvq_f64(vaddq_f64(r0, r1)), vaddvq_f64(vaddq_f64(i0, i1)))
        };

        for (((&a, &b), &c), &d) in xrr.iter().zip(xir).zip(yrr).zip(yir) {
            if CONJ {
                re = a.mul_add(c, b.mul_add(d, re));
                im = a.mul_add(d, (-b).mul_add(c, im));
            } else {
                re = a.mul_add(c, (-b).mul_add(d, re));
                im = a.mul_add(d, b.mul_add(c, im));
            }
        }

        [re, im]
    }

    #[inline]
    pub(super) fn zmul(a: &[[f64; 2]], b: &[[f64; 2]], dst: &mut [[f64; 2]]) {
        let (ac, arem) = a.as_chunks::<2>();
        let (bc, brem) = b.as_chunks::<2>();
        let (dc, drem) = dst.as_chunks_mut::<2>();

        // SAFETY: NEON is mandatory on AArch64; each chunk holds 2 complex pairs.
        unsafe {
            for ((ab, bb), db) in ac.iter().zip(bc).zip(dc) {
                let av = vld2q_f64(ab.as_ptr().cast::<f64>());
                let bv = vld2q_f64(bb.as_ptr().cast::<f64>());

                let dr = vfmsq_f64(vmulq_f64(av.0, bv.0), av.1, bv.1);
                let di = vfmaq_f64(vmulq_f64(av.1, bv.0), av.0, bv.1);

                vst2q_f64(db.as_mut_ptr().cast::<f64>(), float64x2x2_t(dr, di));
            }
        }

        for ((&[ar, ai], &[br, bi]), [dr, di]) in arem.iter().zip(brem).zip(drem.iter_mut()) {
            *dr = ar.mul_add(br, -(ai * bi));
            *di = ar.mul_add(bi, ai * br);
        }
    }

    #[inline]
    pub(super) fn zmul_split(
        ar: &[f64],
        ai: &[f64],
        br: &[f64],
        bi: &[f64],
        dr: &mut [f64],
        di: &mut [f64],
    ) {
        let (arc, arr) = ar.as_chunks::<2>();
        let (aic, air) = ai.as_chunks::<2>();
        let (brc, brr) = br.as_chunks::<2>();
        let (bic, bir) = bi.as_chunks::<2>();
        let (drc, drr) = dr.as_chunks_mut::<2>();
        let (dic, dir) = di.as_chunks_mut::<2>();

        // SAFETY: NEON is mandatory on AArch64; each chunk holds 2 `f64`s.
        unsafe {
            for (((((r1, i1), r2), i2), or), oi) in
                arc.iter().zip(aic).zip(brc).zip(bic).zip(drc).zip(dic)
            {
                let vr1 = vld1q_f64(r1.as_ptr());
                let vi1 = vld1q_f64(i1.as_ptr());
                let vr2 = vld1q_f64(r2.as_ptr());
                let vi2 = vld1q_f64(i2.as_ptr());

                vst1q_f64(or.as_mut_ptr(), vfmsq_f64(vmulq_f64(vr1, vr2), vi1, vi2));
                vst1q_f64(oi.as_mut_ptr(), vfmaq_f64(vmulq_f64(vi1, vr2), vr1, vi2));
            }
        }

        for (((((&r1, &i1), &r2), &i2), or), oi) in arr
            .iter()
            .zip(air)
            .zip(brr)
            .zip(bir)
            .zip(drr.iter_mut())
            .zip(dir.iter_mut())
        {
            *or = r1.mul_add(r2, -(i1 * i2));
            *oi = r1.mul_add(i2, i1 * r2);
        }
    }

    #[inline]
    pub(super) fn caxpy(alpha: [f32; 2], x: &[[f32; 2]], y: &mut [[f32; 2]]) {
        let (xc, xrem) = x.as_chunks::<4>();
        let (yc, yrem) = y.as_chunks_mut::<4>();

        // SAFETY: NEON is mandatory on AArch64; `vld2q_f32` loads 4 complex `[f32; 2]` pairs.
        unsafe {
            let ar = vdupq_n_f32(alpha[0]);
            let ai = vdupq_n_f32(alpha[1]);

            for (xb, yb) in xc.iter().zip(yc) {
                let xv = vld2q_f32(xb.as_ptr().cast::<f32>());
                let yv = vld2q_f32(yb.as_ptr().cast::<f32>());

                let nr = vfmsq_f32(vfmaq_f32(yv.0, ar, xv.0), ai, xv.1);
                let ni = vfmaq_f32(vfmaq_f32(yv.1, ar, xv.1), ai, xv.0);

                vst2q_f32(yb.as_mut_ptr().cast::<f32>(), float32x4x2_t(nr, ni));
            }
        }

        let (ar, ai) = (alpha[0], alpha[1]);

        for (&[xr, xi], [yr, yi]) in xrem.iter().zip(yrem.iter_mut()) {
            *yr = ar.mul_add(xr, (-ai).mul_add(xi, *yr));
            *yi = ar.mul_add(xi, ai.mul_add(xr, *yi));
        }
    }

    #[inline]
    pub(super) fn caxpy_split(
        alpha: [f32; 2],
        xr: &[f32],
        xi: &[f32],
        yr: &mut [f32],
        yi: &mut [f32],
    ) {
        let (xrc, xrr) = xr.as_chunks::<4>();
        let (xic, xir) = xi.as_chunks::<4>();
        let (yrc, yrr) = yr.as_chunks_mut::<4>();
        let (yic, yir) = yi.as_chunks_mut::<4>();

        // SAFETY: NEON is mandatory on AArch64; each chunk holds 4 `f32`s.
        unsafe {
            let ar = vdupq_n_f32(alpha[0]);
            let ai = vdupq_n_f32(alpha[1]);

            for (((r, i), or), oi) in xrc.iter().zip(xic).zip(yrc).zip(yic) {
                let vr = vld1q_f32(r.as_ptr());
                let vi = vld1q_f32(i.as_ptr());
                let cur_r = vld1q_f32(or.as_ptr());
                let cur_i = vld1q_f32(oi.as_ptr());

                vst1q_f32(or.as_mut_ptr(), vfmsq_f32(vfmaq_f32(cur_r, ar, vr), ai, vi));
                vst1q_f32(oi.as_mut_ptr(), vfmaq_f32(vfmaq_f32(cur_i, ar, vi), ai, vr));
            }
        }

        let (ar, ai) = (alpha[0], alpha[1]);

        for (((&r, &i), or), oi) in xrr.iter().zip(xir).zip(yrr.iter_mut()).zip(yir.iter_mut()) {
            *or = ar.mul_add(r, (-ai).mul_add(i, *or));
            *oi = ar.mul_add(i, ai.mul_add(r, *oi));
        }
    }

    #[inline]
    pub(super) fn cdot<const CONJ: bool>(x: &[[f32; 2]], y: &[[f32; 2]]) -> [f32; 2] {
        let (xc, xrem) = x.as_chunks::<4>();
        let (yc, yrem) = y.as_chunks::<4>();

        // SAFETY: NEON is mandatory on AArch64; each chunk holds 4 complex `[f32; 2]` pairs.
        let (mut re, mut im) = unsafe {
            let mut r = vdupq_n_f32(0.0);
            let mut i = vdupq_n_f32(0.0);

            for (xb, yb) in xc.iter().zip(yc) {
                let xv = vld2q_f32(xb.as_ptr().cast::<f32>());
                let yv = vld2q_f32(yb.as_ptr().cast::<f32>());

                if CONJ {
                    r = vfmaq_f32(vfmaq_f32(r, xv.0, yv.0), xv.1, yv.1);
                    i = vfmsq_f32(vfmaq_f32(i, xv.0, yv.1), xv.1, yv.0);
                } else {
                    r = vfmsq_f32(vfmaq_f32(r, xv.0, yv.0), xv.1, yv.1);
                    i = vfmaq_f32(vfmaq_f32(i, xv.0, yv.1), xv.1, yv.0);
                }
            }

            (vaddvq_f32(r), vaddvq_f32(i))
        };

        for (&[xr, xi], &[yr, yi]) in xrem.iter().zip(yrem) {
            if CONJ {
                re = xr.mul_add(yr, xi.mul_add(yi, re));
                im = xr.mul_add(yi, (-xi).mul_add(yr, im));
            } else {
                re = xr.mul_add(yr, (-xi).mul_add(yi, re));
                im = xr.mul_add(yi, xi.mul_add(yr, im));
            }
        }

        [re, im]
    }

    #[inline]
    pub(super) fn cdot_split<const CONJ: bool>(
        xr: &[f32],
        xi: &[f32],
        yr: &[f32],
        yi: &[f32],
    ) -> [f32; 2] {
        let (xrc, xrr) = xr.as_chunks::<4>();
        let (xic, xir) = xi.as_chunks::<4>();
        let (yrc, yrr) = yr.as_chunks::<4>();
        let (yic, yir) = yi.as_chunks::<4>();

        // SAFETY: NEON is mandatory on AArch64; each chunk holds 4 `f32`s.
        let (mut re, mut im) = unsafe {
            let mut r = vdupq_n_f32(0.0);
            let mut i = vdupq_n_f32(0.0);

            for (((a, b), c), d) in xrc.iter().zip(xic).zip(yrc).zip(yic) {
                let ar = vld1q_f32(a.as_ptr());
                let ai = vld1q_f32(b.as_ptr());
                let br = vld1q_f32(c.as_ptr());
                let bi = vld1q_f32(d.as_ptr());

                if CONJ {
                    r = vfmaq_f32(vfmaq_f32(r, ar, br), ai, bi);
                    i = vfmsq_f32(vfmaq_f32(i, ar, bi), ai, br);
                } else {
                    r = vfmsq_f32(vfmaq_f32(r, ar, br), ai, bi);
                    i = vfmaq_f32(vfmaq_f32(i, ar, bi), ai, br);
                }
            }

            (vaddvq_f32(r), vaddvq_f32(i))
        };

        for (((&a, &b), &c), &d) in xrr.iter().zip(xir).zip(yrr).zip(yir) {
            if CONJ {
                re = a.mul_add(c, b.mul_add(d, re));
                im = a.mul_add(d, (-b).mul_add(c, im));
            } else {
                re = a.mul_add(c, (-b).mul_add(d, re));
                im = a.mul_add(d, b.mul_add(c, im));
            }
        }

        [re, im]
    }

    #[inline]
    pub(super) fn cmul(a: &[[f32; 2]], b: &[[f32; 2]], dst: &mut [[f32; 2]]) {
        let (ac, arem) = a.as_chunks::<4>();
        let (bc, brem) = b.as_chunks::<4>();
        let (dc, drem) = dst.as_chunks_mut::<4>();

        // SAFETY: NEON is mandatory on AArch64; each chunk holds 4 complex pairs.
        unsafe {
            for ((ab, bb), db) in ac.iter().zip(bc).zip(dc) {
                let av = vld2q_f32(ab.as_ptr().cast::<f32>());
                let bv = vld2q_f32(bb.as_ptr().cast::<f32>());

                let dr = vfmsq_f32(vmulq_f32(av.0, bv.0), av.1, bv.1);
                let di = vfmaq_f32(vmulq_f32(av.1, bv.0), av.0, bv.1);

                vst2q_f32(db.as_mut_ptr().cast::<f32>(), float32x4x2_t(dr, di));
            }
        }

        for ((&[ar, ai], &[br, bi]), [dr, di]) in arem.iter().zip(brem).zip(drem.iter_mut()) {
            *dr = ar.mul_add(br, -(ai * bi));
            *di = ar.mul_add(bi, ai * br);
        }
    }

    #[inline]
    pub(super) fn cmul_split(
        ar: &[f32],
        ai: &[f32],
        br: &[f32],
        bi: &[f32],
        dr: &mut [f32],
        di: &mut [f32],
    ) {
        let (arc, arr) = ar.as_chunks::<4>();
        let (aic, air) = ai.as_chunks::<4>();
        let (brc, brr) = br.as_chunks::<4>();
        let (bic, bir) = bi.as_chunks::<4>();
        let (drc, drr) = dr.as_chunks_mut::<4>();
        let (dic, dir) = di.as_chunks_mut::<4>();

        // SAFETY: NEON is mandatory on AArch64; each chunk holds 4 `f32`s.
        unsafe {
            for (((((r1, i1), r2), i2), or), oi) in
                arc.iter().zip(aic).zip(brc).zip(bic).zip(drc).zip(dic)
            {
                let vr1 = vld1q_f32(r1.as_ptr());
                let vi1 = vld1q_f32(i1.as_ptr());
                let vr2 = vld1q_f32(r2.as_ptr());
                let vi2 = vld1q_f32(i2.as_ptr());

                vst1q_f32(or.as_mut_ptr(), vfmsq_f32(vmulq_f32(vr1, vr2), vi1, vi2));
                vst1q_f32(oi.as_mut_ptr(), vfmaq_f32(vmulq_f32(vi1, vr2), vr1, vi2));
            }
        }

        for (((((&r1, &i1), &r2), &i2), or), oi) in arr
            .iter()
            .zip(air)
            .zip(brr)
            .zip(bir)
            .zip(drr.iter_mut())
            .zip(dir.iter_mut())
        {
            *or = r1.mul_add(r2, -(i1 * i2));
            *oi = r1.mul_add(i2, i1 * r2);
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx2_complex {
    use core::arch::x86_64::*;

    #[cfg(not(feature = "std"))]
    #[allow(unused_imports)]
    use broomstick_core::Arithmetic as _;

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn zaxpy(alpha: [f64; 2], x: &[[f64; 2]], y: &mut [[f64; 2]]) {
        let (xc, xrem) = x.as_chunks::<2>();
        let (yc, yrem) = y.as_chunks_mut::<2>();
        let ar = _mm256_set1_pd(alpha[0]);
        let ai = _mm256_set1_pd(alpha[1]);

        for (xb, yb) in xc.iter().zip(yc) {
            // SAFETY: each chunk holds 2 complex pairs = 4 `f64`s.
            unsafe {
                let xv = _mm256_loadu_pd(xb.as_ptr().cast::<f64>());
                let yv = _mm256_loadu_pd(yb.as_ptr().cast::<f64>());
                let x_swap = _mm256_permute_pd::<0b0101>(xv);
                // `[ar*xr - ai*xi, ar*xi + ai*xr]` via `fmaddsub`.
                let prod = _mm256_fmaddsub_pd(ar, xv, _mm256_mul_pd(ai, x_swap));
                _mm256_storeu_pd(yb.as_mut_ptr().cast::<f64>(), _mm256_add_pd(yv, prod));
            }
        }

        let (ar_s, ai_s) = (alpha[0], alpha[1]);

        for (&[xr, xi], [yr, yi]) in xrem.iter().zip(yrem.iter_mut()) {
            *yr = ar_s.mul_add(xr, (-ai_s).mul_add(xi, *yr));
            *yi = ar_s.mul_add(xi, ai_s.mul_add(xr, *yi));
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn zmul(a: &[[f64; 2]], b: &[[f64; 2]], dst: &mut [[f64; 2]]) {
        let (ac, arem) = a.as_chunks::<2>();
        let (bc, brem) = b.as_chunks::<2>();
        let (dc, drem) = dst.as_chunks_mut::<2>();

        for ((ab, bb), db) in ac.iter().zip(bc).zip(dc) {
            // SAFETY: each chunk holds 2 complex pairs = 4 `f64`s.
            unsafe {
                let av = _mm256_loadu_pd(ab.as_ptr().cast::<f64>());
                let bv = _mm256_loadu_pd(bb.as_ptr().cast::<f64>());
                let ar = _mm256_movedup_pd(av);
                let ai = _mm256_permute_pd::<0b1111>(av);
                let b_swap = _mm256_permute_pd::<0b0101>(bv);
                let res = _mm256_fmaddsub_pd(ar, bv, _mm256_mul_pd(ai, b_swap));
                _mm256_storeu_pd(db.as_mut_ptr().cast::<f64>(), res);
            }
        }

        for ((&[ar, ai], &[br, bi]), [dr, di]) in arem.iter().zip(brem).zip(drem.iter_mut()) {
            *dr = ar.mul_add(br, -(ai * bi));
            *di = ar.mul_add(bi, ai * br);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn zdot<const CONJ: bool>(x: &[[f64; 2]], y: &[[f64; 2]]) -> [f64; 2] {
        let (xc, xrem) = x.as_chunks::<2>();
        let (yc, yrem) = y.as_chunks::<2>();
        let mut acc_rr = _mm256_setzero_pd();
        let mut acc_ri = _mm256_setzero_pd();

        for (xb, yb) in xc.iter().zip(yc) {
            // SAFETY: each chunk holds 2 complex pairs = 4 `f64`s.
            unsafe {
                let xv = _mm256_loadu_pd(xb.as_ptr().cast::<f64>());
                let yv = _mm256_loadu_pd(yb.as_ptr().cast::<f64>());
                let y_swap = _mm256_permute_pd::<0b0101>(yv);
                // `acc_rr` accumulates `[xr0*yr0, xi0*yi0, xr1*yr1, xi1*yi1]`.
                // `acc_ri` accumulates `[xr0*yi0, xi0*yr0, xr1*yi1, xi1*yr1]`.
                acc_rr = _mm256_fmadd_pd(xv, yv, acc_rr);
                acc_ri = _mm256_fmadd_pd(xv, y_swap, acc_ri);
            }
        }

        let mut rr = [0.0_f64; 4];
        let mut ri = [0.0_f64; 4];

        // SAFETY: aligned stack arrays of length 4.
        unsafe {
            _mm256_storeu_pd(rr.as_mut_ptr(), acc_rr);
            _mm256_storeu_pd(ri.as_mut_ptr(), acc_ri);
        }

        let (mut re, mut im) = if CONJ {
            (
                (rr[0] + rr[1]) + (rr[2] + rr[3]),
                (ri[0] - ri[1]) + (ri[2] - ri[3]),
            )
        } else {
            (
                (rr[0] - rr[1]) + (rr[2] - rr[3]),
                (ri[0] + ri[1]) + (ri[2] + ri[3]),
            )
        };

        for (&[xr, xi], &[yr, yi]) in xrem.iter().zip(yrem) {
            if CONJ {
                re = xr.mul_add(yr, xi.mul_add(yi, re));
                im = xr.mul_add(yi, (-xi).mul_add(yr, im));
            } else {
                re = xr.mul_add(yr, (-xi).mul_add(yi, re));
                im = xr.mul_add(yi, xi.mul_add(yr, im));
            }
        }

        [re, im]
    }
}

//! Pure-Rust fused multiply-add fallbacks and Dekker two-product helper.

pub(super) use crate::scaled::{decompose, scale_pow2};

/// Exact Veltkamp/Dekker two-product residual `a * b - p` for normal `a, b`
/// whose magnitudes do not overflow `2^27 * a` (for example normalized fractions
/// in `[1.0, 2.0)`).
#[inline]
pub(crate) const fn dekker_two_prod_err(a: f64, b: f64, p: f64) -> f64 {
    const SPLIT: f64 = 134_217_729.0; // 2^27 + 1

    let ca = SPLIT * a;
    let ah = ca - (ca - a);
    let al = a - ah;

    let cb = SPLIT * b;
    let bh = cb - (cb - b);
    let bl = b - bh;

    ((ah * bh - p) + ah * bl + al * bh) + al * bl
}

/// Pure-Rust `mul_add` fallback for `f64`.
///
/// Uses Dekker splitting directly in the safe normal band and prescales via
/// exact power-of-two decomposition at extreme exponents so `two_prod(a, b)`
/// retains exact residuals and intermediate product overflow does not corrupt
/// finite fused sums.
#[inline]
pub(crate) fn f64_mul_add(a: f64, b: f64, c: f64) -> f64 {
    if a.is_nan() || b.is_nan() || c.is_nan() {
        return f64::NAN;
    }

    if !a.is_finite() || !b.is_finite() || a == 0.0 || b == 0.0 {
        return a * b + c;
    }

    if !c.is_finite() {
        return c;
    }

    let aa = a.abs();
    let ba = b.abs();

    // Fast path: Dekker splitting and `p + c` cannot overflow or lose bits to subnormals.
    if (1e-145..=1e145).contains(&aa) && (1e-145..=1e145).contains(&ba) && c.abs() <= 1e290 {
        let p = a * b;
        let err = dekker_two_prod_err(a, b, p);
        let sum = p + c;
        let v = sum - p;
        let sum_err = (p - (sum - v)) + (c - v);

        return sum + (sum_err + err);
    }

    // Prescale both factors into [1.0, 2.0) so the two-product decomposition
    // `(pm + em) * 2^pe` is exact across the full IEEE-754 exponent range.
    let (am, ae) = decompose(a);
    let (bm, be) = decompose(b);
    let pm = am * bm;
    let em = dekker_two_prod_err(am, bm, pm);
    let pe = ae + be;

    if c == 0.0 {
        return scale_pow2(pm, pe) + c;
    }

    let (cm, ce) = decompose(c);
    let shift = if pe >= ce { pe } else { ce };
    let p_s = scale_pow2(pm, pe - shift);
    let e_s = scale_pow2(em, pe - shift);
    let c_s = scale_pow2(cm, ce - shift);

    let sum = p_s + c_s;
    let v = sum - p_s;
    let sum_err = (p_s - (sum - v)) + (c_s - v);

    scale_pow2(sum + (sum_err + e_s), shift)
}

/// Pure-Rust `mul_add` fallback for `f32`, computed in `f64` for full accuracy.
#[inline]
pub(crate) fn f32_mul_add(a: f32, b: f32, c: f32) -> f32 {
    let prod = f64::from(a) * f64::from(b);
    (prod + f64::from(c)) as f32
}

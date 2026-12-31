//! Adaptive fast-filter → exact Shewchuk 2D and 3D geometric predicates, plus
//! cancellation-safe Van Oosterom–Strackee triangle solid angle evaluation.
//!
//! Every predicate is `#![no_std]`, `#![forbid(unsafe_code)]`, and performs
//! zero heap allocations. Generic non-degenerate inputs resolve in the IEEE-754
//! fast filter (~10 ns), while collinear, cocircular, coplanar, cospherical,
//! and 1-ULP-perturbed inputs fall through to exact adaptive Shewchuk
//! floating-point expansions.

use broomstick_core::compensated::DoubleDouble;
use broomstick_core::scaled::{decompose, scale_pow2};
use broomstick_core::{Float, Zero};

use crate::expansion::{
    compress_in_place, estimate, fast_expansion_sum_zeroelim, negate_expansion,
    scale_expansion_zeroelim, two_diff_tail, two_prod, two_two_diff,
};

// ============================================================================
// IEEE-754 Binary64 Shewchuk Error-Bound Constants (Unit Roundoff ε = 2^-53)
// ============================================================================

const EPSILON: f64 = f64::EPSILON * 0.5;
const RESULTERRBOUND: f64 = (3.0 + 8.0 * EPSILON) * EPSILON;
const CCWERRBOUND_A: f64 = (3.0 + 16.0 * EPSILON) * EPSILON;
const CCWERRBOUND_B: f64 = (2.0 + 12.0 * EPSILON) * EPSILON;
const CCWERRBOUND_C: f64 = (9.0 + 64.0 * EPSILON) * EPSILON * EPSILON;
const O3DERRBOUND_A: f64 = (7.0 + 56.0 * EPSILON) * EPSILON;
const O3DERRBOUND_B: f64 = (3.0 + 28.0 * EPSILON) * EPSILON;
const O3DERRBOUND_C: f64 = (26.0 + 288.0 * EPSILON) * EPSILON * EPSILON;
const ICCERRBOUND_A: f64 = (10.0 + 96.0 * EPSILON) * EPSILON;
const ICCERRBOUND_B: f64 = (4.0 + 48.0 * EPSILON) * EPSILON;
const ICCERRBOUND_C: f64 = (44.0 + 576.0 * EPSILON) * EPSILON * EPSILON;
const ISPERRBOUND_A: f64 = (16.0 + 224.0 * EPSILON) * EPSILON;
const ISPERRBOUND_B: f64 = (5.0 + 72.0 * EPSILON) * EPSILON;

// ============================================================================
// Orientation & Sign Helpers
// ============================================================================

/// Qualitative orientation of an ordered 2D point triple `(a, b, c)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Orientation {
    /// Positive determinant: `a -> b -> c` turns counterclockwise (`c` is left of `a -> b`).
    CounterClockwise,
    /// Zero determinant: `a`, `b`, and `c` are collinear.
    Collinear,
    /// Negative determinant: `a -> b -> c` turns clockwise (`c` is right of `a -> b`).
    Clockwise,
}

impl Orientation {
    /// Classify a predicate determinant value by its exact sign.
    #[inline]
    #[must_use]
    pub fn from_det(det: f64) -> Self {
        if det > 0.0 {
            Self::CounterClockwise
        } else if det < 0.0 {
            Self::Clockwise
        } else {
            Self::Collinear
        }
    }

    /// Classify an exact integer sign (`-1`, `0`, `+1`).
    #[inline]
    #[must_use]
    pub const fn from_sign_i8(sign: i8) -> Self {
        if sign > 0 {
            Self::CounterClockwise
        } else if sign < 0 {
            Self::Clockwise
        } else {
            Self::Collinear
        }
    }

    /// Convert to `-1` (clockwise), `0` (collinear), or `+1` (counterclockwise).
    #[inline]
    #[must_use]
    pub const fn as_i8(self) -> i8 {
        match self {
            Self::CounterClockwise => 1,
            Self::Collinear => 0,
            Self::Clockwise => -1,
        }
    }

    /// Reverse orientation (swap two vertices).
    #[inline]
    #[must_use]
    pub const fn reverse(self) -> Self {
        match self {
            Self::CounterClockwise => Self::Clockwise,
            Self::Collinear => Self::Collinear,
            Self::Clockwise => Self::CounterClockwise,
        }
    }
}

#[inline]
fn det_to_sign_i8(det: f64) -> i8 {
    if det > 0.0 {
        1
    } else if det < 0.0 {
        -1
    } else {
        0
    }
}

/// Normalize `-0.0` to `+0.0` while preserving all non-zero signs and values.
#[inline]
fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Exact power-of-two coordinate shift `s` chosen to center the exponent range
/// `[e_min, e_max]` of all non-zero coordinates and prevent overflow/underflow
/// in high-degree (`deg = 4` or `5`) exact homogeneous determinants.
fn compute_homogeneous_shift(coords: &[f64], max_exp_limit: i32) -> Option<i32> {
    let mut min_e = i32::MAX;
    let mut max_e = i32::MIN;

    for &c in coords {
        if c != 0.0 && c.is_finite() {
            let (_, e) = decompose(c);

            if e < min_e {
                min_e = e;
            }

            if e > max_e {
                max_e = e;
            }
        }
    }

    if max_e == i32::MIN {
        return None;
    }

    if max_e <= max_exp_limit && min_e >= -max_exp_limit {
        return Some(0);
    }

    // Center the exponent window while ensuring `max_e - shift <= max_exp_limit`.
    let mid = min_e + (max_e - min_e) / 2;
    let shift = mid.max(max_e - max_exp_limit);

    Some(shift)
}

#[inline]
fn unscale_preserving_sign(val: f64, exp_delta: i32) -> f64 {
    if val == 0.0 || !val.is_finite() || exp_delta == 0 {
        return normalize_zero(val);
    }

    let scaled = scale_pow2(val, exp_delta);

    if scaled == 0.0 {
        f64::MIN_POSITIVE.copysign(val)
    } else if scaled.is_infinite() {
        f64::MAX.copysign(val)
    } else {
        scaled
    }
}

// ============================================================================
// 2D Orientation: orient2d_exact (Shewchuk Adaptive A -> B -> C -> D)
// ============================================================================

/// Adaptive exact 2D orientation test (Shewchuk 1997).
///
/// Computes a value with the exact sign of:
///
/// `det([[a[0] - c[0], a[1] - c[1]], [b[0] - c[0], b[1] - c[1]]])`
///
/// - Positive (`> 0.0`) iff `(a, b, c)` is counterclockwise.
/// - Negative (`< 0.0`) iff `(a, b, c)` is clockwise.
/// - Zero (`0.0`) iff `a`, `b`, and `c` are strictly collinear.
///
/// # Examples
///
/// ```
#[cfg_attr(any(doc, doctest), doc = "use broomstick_exact::orient2d_exact;")]
#[cfg_attr(not(any(doc, doctest)), doc = "use broomstick::exact::orient2d_exact;")]
///
/// let eps = 2.0_f64.powi(-53);
/// assert_eq!(orient2d_exact([0.0, 0.0], [1.0, 1.0], [0.5, 0.5]), 0.0);
/// assert!(orient2d_exact([0.0, 0.0], [1.0, 1.0], [0.5, 0.5 + eps]) > 0.0);
/// assert!(orient2d_exact([0.0, 0.0], [1.0, 1.0], [0.5, 0.5 - 0.5 * eps]) < 0.0);
/// ```
#[inline]
#[must_use]
pub fn orient2d_exact(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    let acx = a[0] - c[0];
    let bcy = b[1] - c[1];
    let acy = a[1] - c[1];
    let bcx = b[0] - c[0];

    let detleft = acx * bcy;
    let detright = acy * bcx;
    let det = detleft - detright;

    let left_ok = detleft.is_finite() && (detleft != 0.0 || acx == 0.0 || bcy == 0.0);
    let right_ok = detright.is_finite() && (detright != 0.0 || acy == 0.0 || bcx == 0.0);

    if !left_ok || !right_ok {
        return orient2d_adapt(a, b, c, f64::INFINITY);
    }

    let detsum = if detleft > 0.0 {
        if detright <= 0.0 {
            return normalize_zero(det);
        }

        detleft + detright
    } else if detleft < 0.0 {
        if detright >= 0.0 {
            return normalize_zero(det);
        }

        -detleft - detright
    } else {
        return normalize_zero(det);
    };

    let errbound = CCWERRBOUND_A * detsum;

    if detsum.is_finite() && detsum > 1e-250 && (det >= errbound || -det >= errbound) {
        return det;
    }

    orient2d_adapt(a, b, c, detsum)
}

/// Exact 2D orientation classified into [`Orientation`].
#[inline]
#[must_use]
pub fn orient2d_orientation(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> Orientation {
    Orientation::from_det(orient2d_exact(a, b, c))
}

/// Exact 2D orientation sign as `-1`, `0`, or `+1`.
#[inline]
#[must_use]
pub fn orient2d_sign(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> i8 {
    det_to_sign_i8(orient2d_exact(a, b, c))
}

#[cold]
#[inline(never)]
fn orient2d_adapt(a: [f64; 2], b: [f64; 2], c: [f64; 2], detsum: f64) -> f64 {
    // Canonicalize `(a, b)` on the slow adaptive path so `orient2d_exact(a, b, c) == -orient2d_exact(b, a, c)`
    // holds bit-for-bit identically across all four Shewchuk stages.
    if a == b {
        return 0.0;
    }

    let swap = a[0] > b[0] || (a[0] == b[0] && a[1] > b[1]);
    let (pa, pb) = if swap { (b, a) } else { (a, b) };

    let raw = orient2d_adapt_canonical(pa, pb, c, detsum);

    normalize_zero(if swap { -raw } else { raw })
}

fn orient2d_adapt_canonical(a: [f64; 2], b: [f64; 2], c: [f64; 2], detsum: f64) -> f64 {
    if !detsum.is_finite() || detsum < 1e-250 {
        let coords = [a[0], a[1], b[0], b[1], c[0], c[1]];

        let Some(shift) = compute_homogeneous_shift(&coords, 400) else {
            return 0.0;
        };

        if shift != 0 {
            let s = |v: f64| scale_pow2(v, -shift);
            let sa = [s(a[0]), s(a[1])];
            let sb = [s(b[0]), s(b[1])];
            let sc = [s(c[0]), s(c[1])];
            let det_scaled = orient2d_adapt_canonical(sa, sb, sc, 1.0);

            return unscale_preserving_sign(det_scaled, shift.saturating_mul(2));
        }
    }

    let acx = a[0] - c[0];
    let bcx = b[0] - c[0];
    let acy = a[1] - c[1];
    let bcy = b[1] - c[1];

    // Stage B: exact 2-word products minus each other.
    let (detleft, detlefttail) = two_prod(acx, bcy);
    let (detright, detrighttail) = two_prod(acy, bcx);
    let b_exp = two_two_diff(detleft, detlefttail, detright, detrighttail);

    let mut det = estimate(&b_exp);
    let errbound_b = CCWERRBOUND_B * detsum;

    if det >= errbound_b || -det >= errbound_b {
        return det;
    }

    // Stage C: incorporate coordinate difference roundoff tails.
    let acxtail = two_diff_tail(a[0], c[0], acx);
    let bcxtail = two_diff_tail(b[0], c[0], bcx);
    let acytail = two_diff_tail(a[1], c[1], acy);
    let bcytail = two_diff_tail(b[1], c[1], bcy);

    if acxtail == 0.0 && acytail == 0.0 && bcxtail == 0.0 && bcytail == 0.0 {
        return det;
    }

    let errbound_c = CCWERRBOUND_C * detsum + RESULTERRBOUND * det.abs();
    det += (acx * bcytail + bcy * acxtail) - (acy * bcxtail + bcx * acytail);

    if det >= errbound_c || -det >= errbound_c {
        return det;
    }

    // Stage D: full exact expansion.
    let (s1, s0) = two_prod(acxtail, bcy);
    let (t1, t0) = two_prod(acytail, bcx);
    let u = two_two_diff(s1, s0, t1, t0);
    let mut c1 = [0.0_f64; 8];
    let c1len = fast_expansion_sum_zeroelim(&b_exp, &u, &mut c1);

    let (s1, s0) = two_prod(acx, bcytail);
    let (t1, t0) = two_prod(acy, bcxtail);
    let u = two_two_diff(s1, s0, t1, t0);
    let mut c2 = [0.0_f64; 12];
    let c2len = fast_expansion_sum_zeroelim(&c1[..c1len], &u, &mut c2);

    let (s1, s0) = two_prod(acxtail, bcytail);
    let (t1, t0) = two_prod(acytail, bcxtail);
    let u = two_two_diff(s1, s0, t1, t0);
    let mut d = [0.0_f64; 16];
    let dlen = fast_expansion_sum_zeroelim(&c2[..c2len], &u, &mut d);

    d[dlen - 1]
}

// ============================================================================
// 2D Incircle: incircle2d_exact (Adaptive Fast Filter -> Exact Expansion)
// ============================================================================

/// Adaptive exact 2D incircle test (Shewchuk 1997).
///
/// When `(a, b, c)` is counterclockwise (`orient2d_exact(a, b, c) > 0.0`):
/// - Positive (`> 0.0`) iff `d` lies strictly inside the circumcircle of `(a, b, c)`.
/// - Negative (`< 0.0`) iff `d` lies strictly outside the circumcircle.
/// - Zero (`0.0`) iff `a`, `b`, `c`, and `d` are strictly cocircular.
///
/// # Examples
///
/// ```
#[cfg_attr(any(doc, doctest), doc = "use broomstick_exact::incircle2d_exact;")]
#[cfg_attr(
    not(any(doc, doctest)),
    doc = "use broomstick::exact::incircle2d_exact;"
)]
///
/// let a = [1.0, 0.0];
/// let b = [0.0, 1.0];
/// let c = [-1.0, 0.0];
/// assert_eq!(incircle2d_exact(a, b, c, [0.0, -1.0]), 0.0);
/// assert!(incircle2d_exact(a, b, c, [0.0, 0.0]) > 0.0);
/// assert!(incircle2d_exact(a, b, c, [0.0, -2.0]) < 0.0);
/// ```
#[inline]
#[must_use]
pub fn incircle2d_exact(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> f64 {
    let adx = a[0] - d[0];
    let bdx = b[0] - d[0];
    let cdx = c[0] - d[0];
    let ady = a[1] - d[1];
    let bdy = b[1] - d[1];
    let cdy = c[1] - d[1];

    let bdxcdy = bdx * cdy;
    let cdxbdy = cdx * bdy;
    let alift = adx * adx + ady * ady;

    let cdxady = cdx * ady;
    let adxcdy = adx * cdy;
    let blift = bdx * bdx + bdy * bdy;

    let adxbdy = adx * bdy;
    let bdxady = bdx * ady;
    let clift = cdx * cdx + cdy * cdy;

    let det = alift * (bdxcdy - cdxbdy) + blift * (cdxady - adxcdy) + clift * (adxbdy - bdxady);

    let permanent = (bdxcdy.abs() + cdxbdy.abs()) * alift
        + (cdxady.abs() + adxcdy.abs()) * blift
        + (adxbdy.abs() + bdxady.abs()) * clift;
    let errbound = ICCERRBOUND_A * permanent;

    if permanent.is_finite() && permanent > 1e-250 && (det > errbound || -det > errbound) {
        return det;
    }

    incircle2d_adapt(a, b, c, d, permanent)
}

/// Exact 2D incircle sign as `-1`, `0`, or `+1`.
#[inline]
#[must_use]
pub fn incircle2d_sign(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> i8 {
    det_to_sign_i8(incircle2d_exact(a, b, c, d))
}

#[cold]
#[inline(never)]
fn incircle2d_adapt(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2], permanent: f64) -> f64 {
    if !permanent.is_finite() || permanent < 1e-250 {
        return incircle2d_exact_full(a, b, c, d);
    }

    let adx = a[0] - d[0];
    let bdx = b[0] - d[0];
    let cdx = c[0] - d[0];
    let ady = a[1] - d[1];
    let bdy = b[1] - d[1];
    let cdy = c[1] - d[1];

    // Stage B: exact 2×2 minors multiplied by exact lifted norms.
    let (bdxcdy1, bdxcdy0) = two_prod(bdx, cdy);
    let (cdxbdy1, cdxbdy0) = two_prod(cdx, bdy);
    let bc = two_two_diff(bdxcdy1, bdxcdy0, cdxbdy1, cdxbdy0);

    let mut axbc = [0.0_f64; 8];
    let axbc_len = scale_expansion_zeroelim(&bc, adx, &mut axbc);
    let mut axxbc = [0.0_f64; 16];
    let axxbc_len = scale_expansion_zeroelim(&axbc[..axbc_len], adx, &mut axxbc);

    let mut aybc = [0.0_f64; 8];
    let aybc_len = scale_expansion_zeroelim(&bc, ady, &mut aybc);
    let mut ayybc = [0.0_f64; 16];
    let ayybc_len = scale_expansion_zeroelim(&aybc[..aybc_len], ady, &mut ayybc);

    let mut adet = [0.0_f64; 32];
    let alen = fast_expansion_sum_zeroelim(&axxbc[..axxbc_len], &ayybc[..ayybc_len], &mut adet);

    let (cdxady1, cdxady0) = two_prod(cdx, ady);
    let (adxcdy1, adxcdy0) = two_prod(adx, cdy);
    let ca = two_two_diff(cdxady1, cdxady0, adxcdy1, adxcdy0);

    let mut bxca = [0.0_f64; 8];
    let bxca_len = scale_expansion_zeroelim(&ca, bdx, &mut bxca);
    let mut bxxca = [0.0_f64; 16];
    let bxxca_len = scale_expansion_zeroelim(&bxca[..bxca_len], bdx, &mut bxxca);

    let mut byca = [0.0_f64; 8];
    let byca_len = scale_expansion_zeroelim(&ca, bdy, &mut byca);
    let mut byyca = [0.0_f64; 16];
    let byyca_len = scale_expansion_zeroelim(&byca[..byca_len], bdy, &mut byyca);

    let mut bdet = [0.0_f64; 32];
    let blen = fast_expansion_sum_zeroelim(&bxxca[..bxxca_len], &byyca[..byyca_len], &mut bdet);

    let (adxbdy1, adxbdy0) = two_prod(adx, bdy);
    let (bdxady1, bdxady0) = two_prod(bdx, ady);
    let ab = two_two_diff(adxbdy1, adxbdy0, bdxady1, bdxady0);

    let mut cxab = [0.0_f64; 8];
    let cxab_len = scale_expansion_zeroelim(&ab, cdx, &mut cxab);
    let mut cxxab = [0.0_f64; 16];
    let cxxab_len = scale_expansion_zeroelim(&cxab[..cxab_len], cdx, &mut cxxab);

    let mut cyab = [0.0_f64; 8];
    let cyab_len = scale_expansion_zeroelim(&ab, cdy, &mut cyab);
    let mut cyyab = [0.0_f64; 16];
    let cyyab_len = scale_expansion_zeroelim(&cyab[..cyab_len], cdy, &mut cyyab);

    let mut cdet = [0.0_f64; 32];
    let clen = fast_expansion_sum_zeroelim(&cxxab[..cxxab_len], &cyyab[..cyyab_len], &mut cdet);

    let mut abdet = [0.0_f64; 64];
    let ablen = fast_expansion_sum_zeroelim(&adet[..alen], &bdet[..blen], &mut abdet);

    let mut fin = [0.0_f64; 96];
    let finlen = fast_expansion_sum_zeroelim(&abdet[..ablen], &cdet[..clen], &mut fin);

    let mut det = estimate(&fin[..finlen]);

    if !det.is_finite() {
        return incircle2d_exact_full(a, b, c, d);
    }

    let errbound_b = ICCERRBOUND_B * permanent;

    if det >= errbound_b || -det >= errbound_b {
        return det;
    }

    // Stage C: check coordinate tails and first-order tail error bound.
    let adxtail = two_diff_tail(a[0], d[0], adx);
    let adytail = two_diff_tail(a[1], d[1], ady);
    let bdxtail = two_diff_tail(b[0], d[0], bdx);
    let bdytail = two_diff_tail(b[1], d[1], bdy);
    let cdxtail = two_diff_tail(c[0], d[0], cdx);
    let cdytail = two_diff_tail(c[1], d[1], cdy);

    if adxtail == 0.0
        && bdxtail == 0.0
        && cdxtail == 0.0
        && adytail == 0.0
        && bdytail == 0.0
        && cdytail == 0.0
    {
        return normalize_zero(det);
    }

    let errbound_c = ICCERRBOUND_C * permanent + RESULTERRBOUND * det.abs();
    det += ((adx * adx + ady * ady)
        * ((bdx * cdytail + cdy * bdxtail) - (bdy * cdxtail + cdx * bdytail))
        + 2.0 * (adx * adxtail + ady * adytail) * (bdx * cdy - bdy * cdx))
        + ((bdx * bdx + bdy * bdy)
            * ((cdx * adytail + ady * cdxtail) - (cdy * adxtail + adx * cdytail))
            + 2.0 * (bdx * bdxtail + bdy * bdytail) * (cdx * ady - cdy * adx))
        + ((cdx * cdx + cdy * cdy)
            * ((adx * bdytail + bdy * adxtail) - (ady * bdxtail + bdx * adytail))
            + 2.0 * (cdx * cdxtail + cdy * cdytail) * (adx * bdy - ady * bdx));

    if det >= errbound_c || -det >= errbound_c {
        return det;
    }

    // Stage D: exact homogeneous 4×4 expansion with exponent-centered power-of-two scaling.
    incircle2d_exact_full(a, b, c, d)
}

/// Exact 2×2 minor `p[0]*q[1] - q[0]*p[1]` as a 4-limb expansion.
#[inline]
fn minor2_xy(p: [f64; 2], q: [f64; 2]) -> [f64; 4] {
    let (p1, p0) = two_prod(p[0], q[1]);
    let (q1, q0) = two_prod(q[0], p[1]);

    two_two_diff(p1, p0, q1, q0)
}

/// Exact 2D lifted term `(p[0]^2 + p[1]^2) * minor`, writing up to `96` limbs.
fn lift_2d_expansion(minor: &[f64], p: [f64; 2], out: &mut [f64; 96]) -> usize {
    let mut px = [0.0_f64; 24];
    let px_len = scale_expansion_zeroelim(minor, p[0], &mut px);
    let mut pxx = [0.0_f64; 48];
    let pxx_len = scale_expansion_zeroelim(&px[..px_len], p[0], &mut pxx);

    let mut py = [0.0_f64; 24];
    let py_len = scale_expansion_zeroelim(minor, p[1], &mut py);
    let mut pyy = [0.0_f64; 48];
    let pyy_len = scale_expansion_zeroelim(&py[..py_len], p[1], &mut pyy);

    fast_expansion_sum_zeroelim(&pxx[..pxx_len], &pyy[..pyy_len], out)
}

/// Exact 4×4 homogeneous `incircle2d` evaluation with zero heap allocation.
fn incircle2d_exact_full(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> f64 {
    let coords = [a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]];

    let Some(shift) = compute_homogeneous_shift(&coords, 220) else {
        return 0.0;
    };

    let s = |v: f64| if shift == 0 { v } else { scale_pow2(v, -shift) };
    let pa = [s(a[0]), s(a[1])];
    let pb = [s(b[0]), s(b[1])];
    let pc = [s(c[0]), s(c[1])];
    let pd = [s(d[0]), s(d[1])];

    let ab = minor2_xy(pa, pb);
    let bc = minor2_xy(pb, pc);
    let cd = minor2_xy(pc, pd);
    let da = minor2_xy(pd, pa);
    let ac = minor2_xy(pa, pc);
    let bd = minor2_xy(pb, pd);

    let mut tmp8 = [0.0_f64; 8];

    // orient2d(b, c, d) = bc + cd - bd
    let t_len = fast_expansion_sum_zeroelim(&bc, &cd, &mut tmp8);
    let mut neg_bd = bd;
    negate_expansion(&mut neg_bd);
    let mut bcd = [0.0_f64; 12];
    let bcd_len = fast_expansion_sum_zeroelim(&tmp8[..t_len], &neg_bd, &mut bcd);

    // -orient2d(a, c, d) = -(ac + cd + da) -> compute +(ac + cd + da) and negate
    let t_len = fast_expansion_sum_zeroelim(&ac, &cd, &mut tmp8);
    let mut acd = [0.0_f64; 12];
    let acd_len = fast_expansion_sum_zeroelim(&tmp8[..t_len], &da, &mut acd);
    negate_expansion(&mut acd[..acd_len]);

    // orient2d(a, b, d) = ab + bd + da
    let t_len = fast_expansion_sum_zeroelim(&ab, &bd, &mut tmp8);
    let mut abd = [0.0_f64; 12];
    let abd_len = fast_expansion_sum_zeroelim(&tmp8[..t_len], &da, &mut abd);

    // -orient2d(a, b, c) = -(ab + bc - ac)
    let t_len = fast_expansion_sum_zeroelim(&ab, &bc, &mut tmp8);
    let mut neg_ac = ac;
    negate_expansion(&mut neg_ac);
    let mut abc = [0.0_f64; 12];
    let abc_len = fast_expansion_sum_zeroelim(&tmp8[..t_len], &neg_ac, &mut abc);
    negate_expansion(&mut abc[..abc_len]);

    let mut adet = [0.0_f64; 96];
    let alen = lift_2d_expansion(&bcd[..bcd_len], pa, &mut adet);

    let mut bdet = [0.0_f64; 96];
    let blen = lift_2d_expansion(&acd[..acd_len], pb, &mut bdet);

    let mut cdet = [0.0_f64; 96];
    let clen = lift_2d_expansion(&abd[..abd_len], pc, &mut cdet);

    let mut ddet = [0.0_f64; 96];
    let dlen = lift_2d_expansion(&abc[..abc_len], pd, &mut ddet);

    let mut abdet = [0.0_f64; 192];
    let ablen = fast_expansion_sum_zeroelim(&adet[..alen], &bdet[..blen], &mut abdet);

    let mut cddet = [0.0_f64; 192];
    let cdlen = fast_expansion_sum_zeroelim(&cdet[..clen], &ddet[..dlen], &mut cddet);

    let mut fin = [0.0_f64; 384];
    let finlen = fast_expansion_sum_zeroelim(&abdet[..ablen], &cddet[..cdlen], &mut fin);

    unscale_preserving_sign(fin[finlen - 1], shift.saturating_mul(4))
}

// ============================================================================
// 3D Orientation: orient3d_exact (Shewchuk Adaptive A -> B -> C -> D)
// ============================================================================

/// Adaptive exact 3D orientation test (Shewchuk 1997).
///
/// Computes a value with the exact sign of:
///
/// `det([a - d, b - d, c - d]) = ((a - d) × (b - d)) · (c - d)`
///
/// - Positive (`> 0.0`) iff `d` lies below the oriented plane `(a, b, c)`
///   (where `(a, b, c)` appear counterclockwise when viewed from above).
/// - Negative (`< 0.0`) iff `d` lies above the oriented plane `(a, b, c)`.
/// - Zero (`0.0`) iff `a`, `b`, `c`, and `d` are strictly coplanar.
///
/// # Sign Convention
///
/// Shewchuk's `orient3d(a, b, c, d)` evaluates `det([a - d, b - d, c - d])`,
/// which is the negation of the right-handed tetrahedron Jacobian
/// `det([b - a, c - a, d - a])`. To test the right-handed Jacobian sign of
/// tetrahedron `(a, b, c, d)`, evaluate `orient3d_exact(b, c, d, a)`
/// (equivalently `-orient3d_exact(a, b, c, d)`).
///
/// # Examples
///
/// ```
#[cfg_attr(any(doc, doctest), doc = "use broomstick_exact::orient3d_exact;")]
#[cfg_attr(not(any(doc, doctest)), doc = "use broomstick::exact::orient3d_exact;")]
///
/// let a = [1.0, 0.0, 0.0];
/// let b = [0.0, 1.0, 0.0];
/// let c = [0.0, 0.0, 1.0];
/// assert!(orient3d_exact(a, b, c, [0.0, 0.0, 0.0]) > 0.0);
/// assert_eq!(orient3d_exact(a, b, c, [0.5, 0.5, 0.0]), 0.0);
/// ```
#[inline]
#[must_use]
pub fn orient3d_exact(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    let adx = a[0] - d[0];
    let bdx = b[0] - d[0];
    let cdx = c[0] - d[0];
    let ady = a[1] - d[1];
    let bdy = b[1] - d[1];
    let cdy = c[1] - d[1];
    let adz = a[2] - d[2];
    let bdz = b[2] - d[2];
    let cdz = c[2] - d[2];

    let bdxcdy = bdx * cdy;
    let cdxbdy = cdx * bdy;

    let cdxady = cdx * ady;
    let adxcdy = adx * cdy;

    let adxbdy = adx * bdy;
    let bdxady = bdx * ady;

    let det = adz * (bdxcdy - cdxbdy) + bdz * (cdxady - adxcdy) + cdz * (adxbdy - bdxady);

    let permanent = (bdxcdy.abs() + cdxbdy.abs()) * adz.abs()
        + (cdxady.abs() + adxcdy.abs()) * bdz.abs()
        + (adxbdy.abs() + bdxady.abs()) * cdz.abs();
    let errbound = O3DERRBOUND_A * permanent;

    if permanent.is_finite() && permanent > 1e-250 && (det > errbound || -det > errbound) {
        return det;
    }

    orient3d_adapt(a, b, c, d, permanent)
}

/// Exact 3D orientation sign as `-1`, `0`, or `+1`.
#[inline]
#[must_use]
pub fn orient3d_sign(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> i8 {
    det_to_sign_i8(orient3d_exact(a, b, c, d))
}

#[cold]
#[inline(never)]
fn orient3d_adapt(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3], permanent: f64) -> f64 {
    if !permanent.is_finite() || permanent < 1e-250 {
        return orient3d_exact_full(a, b, c, d);
    }

    let adx = a[0] - d[0];
    let bdx = b[0] - d[0];
    let cdx = c[0] - d[0];
    let ady = a[1] - d[1];
    let bdy = b[1] - d[1];
    let cdy = c[1] - d[1];
    let adz = a[2] - d[2];
    let bdz = b[2] - d[2];
    let cdz = c[2] - d[2];

    // Stage B: exact 2×2 minors scaled by z differences.
    let (bdxcdy1, bdxcdy0) = two_prod(bdx, cdy);
    let (cdxbdy1, cdxbdy0) = two_prod(cdx, bdy);
    let bc = two_two_diff(bdxcdy1, bdxcdy0, cdxbdy1, cdxbdy0);
    let mut adet = [0.0_f64; 8];
    let alen = scale_expansion_zeroelim(&bc, adz, &mut adet);

    let (cdxady1, cdxady0) = two_prod(cdx, ady);
    let (adxcdy1, adxcdy0) = two_prod(adx, cdy);
    let ca = two_two_diff(cdxady1, cdxady0, adxcdy1, adxcdy0);
    let mut bdet = [0.0_f64; 8];
    let blen = scale_expansion_zeroelim(&ca, bdz, &mut bdet);

    let (adxbdy1, adxbdy0) = two_prod(adx, bdy);
    let (bdxady1, bdxady0) = two_prod(bdx, ady);
    let ab = two_two_diff(adxbdy1, adxbdy0, bdxady1, bdxady0);
    let mut cdet = [0.0_f64; 8];
    let clen = scale_expansion_zeroelim(&ab, cdz, &mut cdet);

    let mut abdet = [0.0_f64; 16];
    let ablen = fast_expansion_sum_zeroelim(&adet[..alen], &bdet[..blen], &mut abdet);

    let mut fin = [0.0_f64; 24];
    let finlen = fast_expansion_sum_zeroelim(&abdet[..ablen], &cdet[..clen], &mut fin);

    let mut det = estimate(&fin[..finlen]);

    if !det.is_finite() {
        return orient3d_exact_full(a, b, c, d);
    }

    let errbound_b = O3DERRBOUND_B * permanent;

    if det >= errbound_b || -det >= errbound_b {
        return det;
    }

    // Stage C: check tails and first-order correction.
    let adxtail = two_diff_tail(a[0], d[0], adx);
    let bdxtail = two_diff_tail(b[0], d[0], bdx);
    let cdxtail = two_diff_tail(c[0], d[0], cdx);
    let adytail = two_diff_tail(a[1], d[1], ady);
    let bdytail = two_diff_tail(b[1], d[1], bdy);
    let cdytail = two_diff_tail(c[1], d[1], cdy);
    let adztail = two_diff_tail(a[2], d[2], adz);
    let bdztail = two_diff_tail(b[2], d[2], bdz);
    let cdztail = two_diff_tail(c[2], d[2], cdz);

    if adxtail == 0.0
        && bdxtail == 0.0
        && cdxtail == 0.0
        && adytail == 0.0
        && bdytail == 0.0
        && cdytail == 0.0
        && adztail == 0.0
        && bdztail == 0.0
        && cdztail == 0.0
    {
        return normalize_zero(det);
    }

    let errbound_c = O3DERRBOUND_C * permanent + RESULTERRBOUND * det.abs();
    det += (adz * ((bdx * cdytail + cdy * bdxtail) - (bdy * cdxtail + cdx * bdytail))
        + adztail * (bdx * cdy - bdy * cdx))
        + (bdz * ((cdx * adytail + ady * cdxtail) - (cdy * adxtail + adx * cdytail))
            + bdztail * (cdx * ady - cdy * adx))
        + (cdz * ((adx * bdytail + bdy * adxtail) - (ady * bdxtail + bdx * adytail))
            + cdztail * (adx * bdy - ady * bdx));

    if det >= errbound_c || -det >= errbound_c {
        return det;
    }

    // Stage D: exact homogeneous 4×4 expansion with exponent-centered power-of-two scaling.
    orient3d_exact_full(a, b, c, d)
}

fn orient3d_exact_full(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    let coords = [
        a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], d[0], d[1], d[2],
    ];

    let Some(shift) = compute_homogeneous_shift(&coords, 300) else {
        return 0.0;
    };

    let s = |v: f64| if shift == 0 { v } else { scale_pow2(v, -shift) };
    let pa = [s(a[0]), s(a[1]), s(a[2])];
    let pb = [s(b[0]), s(b[1]), s(b[2])];
    let pc = [s(c[0]), s(c[1]), s(c[2])];
    let pd = [s(d[0]), s(d[1]), s(d[2])];

    let mut out = [0.0_f64; 96];
    let len = orient3d_exact_expansion(pa, pb, pc, pd, &mut out);

    unscale_preserving_sign(out[len - 1], shift.saturating_mul(3))
}

/// Compute the exact expansion of `orient3d(a, b, c, d)` into `out[..len]`,
/// returning `len >= 1` (`<= 96`, compressed in place).
fn orient3d_exact_expansion(
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    d: [f64; 3],
    out: &mut [f64; 96],
) -> usize {
    let ab = minor2_xy([a[0], a[1]], [b[0], b[1]]);
    let bc = minor2_xy([b[0], b[1]], [c[0], c[1]]);
    let cd = minor2_xy([c[0], c[1]], [d[0], d[1]]);
    let da = minor2_xy([d[0], d[1]], [a[0], a[1]]);
    let ac = minor2_xy([a[0], a[1]], [c[0], c[1]]);
    let bd = minor2_xy([b[0], b[1]], [d[0], d[1]]);

    let mut tmp8 = [0.0_f64; 8];

    // +az * orient2d(b, c, d) = +az * (bc + cd - bd)
    let t_len = fast_expansion_sum_zeroelim(&bc, &cd, &mut tmp8);
    let mut neg_bd = bd;
    negate_expansion(&mut neg_bd);
    let mut bcd = [0.0_f64; 12];
    let bcd_len = fast_expansion_sum_zeroelim(&tmp8[..t_len], &neg_bd, &mut bcd);
    let mut adet = [0.0_f64; 24];
    let alen = scale_expansion_zeroelim(&bcd[..bcd_len], a[2], &mut adet);

    // -bz * orient2d(a, c, d) = -bz * (ac + cd + da)
    let t_len = fast_expansion_sum_zeroelim(&ac, &cd, &mut tmp8);
    let mut acd = [0.0_f64; 12];
    let acd_len = fast_expansion_sum_zeroelim(&tmp8[..t_len], &da, &mut acd);
    let mut bdet = [0.0_f64; 24];
    let blen = scale_expansion_zeroelim(&acd[..acd_len], -b[2], &mut bdet);

    // +cz * orient2d(a, b, d) = +cz * (ab + bd + da)
    let t_len = fast_expansion_sum_zeroelim(&ab, &bd, &mut tmp8);
    let mut abd = [0.0_f64; 12];
    let abd_len = fast_expansion_sum_zeroelim(&tmp8[..t_len], &da, &mut abd);
    let mut cdet = [0.0_f64; 24];
    let clen = scale_expansion_zeroelim(&abd[..abd_len], c[2], &mut cdet);

    // -dz * orient2d(a, b, c) = -dz * (ab + bc - ac)
    let t_len = fast_expansion_sum_zeroelim(&ab, &bc, &mut tmp8);
    let mut neg_ac = ac;
    negate_expansion(&mut neg_ac);
    let mut abc = [0.0_f64; 12];
    let abc_len = fast_expansion_sum_zeroelim(&tmp8[..t_len], &neg_ac, &mut abc);
    let mut ddet = [0.0_f64; 24];
    let dlen = scale_expansion_zeroelim(&abc[..abc_len], -d[2], &mut ddet);

    let mut abdet = [0.0_f64; 48];
    let ablen = fast_expansion_sum_zeroelim(&adet[..alen], &bdet[..blen], &mut abdet);

    let mut cddet = [0.0_f64; 48];
    let cdlen = fast_expansion_sum_zeroelim(&cdet[..clen], &ddet[..dlen], &mut cddet);

    let total_len = fast_expansion_sum_zeroelim(&abdet[..ablen], &cddet[..cdlen], out);

    compress_in_place(&mut out[..total_len])
}

// ============================================================================
// 3D Insphere: insphere3d_exact (Adaptive Fast Filter -> Exact Expansion)
// ============================================================================

/// Adaptive exact 3D insphere test (Shewchuk 1997).
///
/// When `orient3d_exact(a, b, c, d) > 0.0`:
/// - Positive (`> 0.0`) iff `e` lies strictly inside the circumsphere of `(a, b, c, d)`.
/// - Negative (`< 0.0`) iff `e` lies strictly outside the circumsphere.
/// - Zero (`0.0`) iff `a`, `b`, `c`, `d`, and `e` are strictly cospherical.
///
/// # Examples
///
/// ```
#[cfg_attr(any(doc, doctest), doc = "use broomstick_exact::insphere3d_exact;")]
#[cfg_attr(
    not(any(doc, doctest)),
    doc = "use broomstick::exact::insphere3d_exact;"
)]
///
/// let a = [1.0, 0.0, 0.0];
/// let b = [0.0, 1.0, 0.0];
/// let c = [0.0, 0.0, 1.0];
/// let d = [0.0, 0.0, 0.0];
/// assert!(insphere3d_exact(a, b, c, d, [0.5, 0.5, 0.5]) > 0.0);
/// assert_eq!(insphere3d_exact(a, b, c, d, [1.0, 1.0, 1.0]), 0.0);
/// assert!(insphere3d_exact(a, b, c, d, [2.0, 2.0, 2.0]) < 0.0);
/// ```
#[inline]
#[must_use]
pub fn insphere3d_exact(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3], e: [f64; 3]) -> f64 {
    let aex = a[0] - e[0];
    let bex = b[0] - e[0];
    let cex = c[0] - e[0];
    let dex = d[0] - e[0];
    let aey = a[1] - e[1];
    let bey = b[1] - e[1];
    let cey = c[1] - e[1];
    let dey = d[1] - e[1];
    let aez = a[2] - e[2];
    let bez = b[2] - e[2];
    let cez = c[2] - e[2];
    let dez = d[2] - e[2];

    let aexbey = aex * bey;
    let bexaey = bex * aey;
    let ab = aexbey - bexaey;

    let bexcey = bex * cey;
    let cexbey = cex * bey;
    let bc = bexcey - cexbey;

    let cexdey = cex * dey;
    let dexcey = dex * cey;
    let cd = cexdey - dexcey;

    let dexaey = dex * aey;
    let aexdey = aex * dey;
    let da = dexaey - aexdey;

    let aexcey = aex * cey;
    let cexaey = cex * aey;
    let ac = aexcey - cexaey;

    let bexdey = bex * dey;
    let dexbey = dex * bey;
    let bd = bexdey - dexbey;

    let abc = aez * bc - bez * ac + cez * ab;
    let bcd = bez * cd - cez * bd + dez * bc;
    let cda = cez * da + dez * ac + aez * cd;
    let dab = dez * ab + aez * bd + bez * da;

    let alift = aex * aex + aey * aey + aez * aez;
    let blift = bex * bex + bey * bey + bez * bez;
    let clift = cex * cex + cey * cey + cez * cez;
    let dlift = dex * dex + dey * dey + dez * dez;

    let det = (dlift * abc - clift * dab) + (blift * cda - alift * bcd);

    let aezplus = aez.abs();
    let bezplus = bez.abs();
    let cezplus = cez.abs();
    let dezplus = dez.abs();

    let aexbeyplus = aexbey.abs();
    let bexaeyplus = bexaey.abs();
    let bexceyplus = bexcey.abs();
    let cexbeyplus = cexbey.abs();
    let cexdeyplus = cexdey.abs();
    let dexceyplus = dexcey.abs();
    let dexaeyplus = dexaey.abs();
    let aexdeyplus = aexdey.abs();
    let aexceyplus = aexcey.abs();
    let cexaeyplus = cexaey.abs();
    let bexdeyplus = bexdey.abs();
    let dexbeyplus = dexbey.abs();

    let permanent = ((cexdeyplus + dexceyplus) * bezplus
        + (dexbeyplus + bexdeyplus) * cezplus
        + (bexceyplus + cexbeyplus) * dezplus)
        * alift
        + ((dexaeyplus + aexdeyplus) * cezplus
            + (aexceyplus + cexaeyplus) * dezplus
            + (cexdeyplus + dexceyplus) * aezplus)
            * blift
        + ((aexbeyplus + bexaeyplus) * dezplus
            + (bexdeyplus + dexbeyplus) * aezplus
            + (dexaeyplus + aexdeyplus) * bezplus)
            * clift
        + ((bexceyplus + cexbeyplus) * aezplus
            + (cexaeyplus + aexceyplus) * bezplus
            + (aexbeyplus + bexaeyplus) * cezplus)
            * dlift;

    let errbound = ISPERRBOUND_A * permanent;

    if permanent.is_finite() && permanent > 1e-250 && (det > errbound || -det > errbound) {
        return det;
    }

    insphere3d_adapt(a, b, c, d, e, permanent)
}

/// Exact 3D insphere sign as `-1`, `0`, or `+1`.
#[inline]
#[must_use]
pub fn insphere3d_sign(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3], e: [f64; 3]) -> i8 {
    det_to_sign_i8(insphere3d_exact(a, b, c, d, e))
}

/// Exact 3D lifted expansion `(p[0]^2 + p[1]^2 + p[2]^2) * minor`, compressed into `out`.
fn lift_3d_compressed(minor: &[f64], p: [f64; 3], negate: bool, out: &mut [f64; 1152]) -> usize {
    let mut sx1 = [0.0_f64; 192];
    let sx1_len = scale_expansion_zeroelim(minor, p[0], &mut sx1);
    let mut sxx = [0.0_f64; 384];
    let sxx_len = scale_expansion_zeroelim(&sx1[..sx1_len], p[0], &mut sxx);
    let sxx_len = compress_in_place(&mut sxx[..sxx_len]);

    let mut sy1 = [0.0_f64; 192];
    let sy1_len = scale_expansion_zeroelim(minor, p[1], &mut sy1);
    let mut syy = [0.0_f64; 384];
    let syy_len = scale_expansion_zeroelim(&sy1[..sy1_len], p[1], &mut syy);
    let syy_len = compress_in_place(&mut syy[..syy_len]);

    let mut sz1 = [0.0_f64; 192];
    let sz1_len = scale_expansion_zeroelim(minor, p[2], &mut sz1);
    let mut szz = [0.0_f64; 384];
    let szz_len = scale_expansion_zeroelim(&sz1[..sz1_len], p[2], &mut szz);
    let szz_len = compress_in_place(&mut szz[..szz_len]);

    let mut sxy = [0.0_f64; 768];
    let sxy_len = fast_expansion_sum_zeroelim(&sxx[..sxx_len], &syy[..syy_len], &mut sxy);

    let total_len = fast_expansion_sum_zeroelim(&sxy[..sxy_len], &szz[..szz_len], out);
    let comp_len = compress_in_place(&mut out[..total_len]);

    if negate {
        negate_expansion(&mut out[..comp_len]);
    }

    comp_len
}

#[cold]
#[inline(never)]
fn insphere3d_adapt(
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    d: [f64; 3],
    e: [f64; 3],
    permanent: f64,
) -> f64 {
    if !permanent.is_finite() || permanent < 1e-250 {
        return insphere3d_exact_full(a, b, c, d, e);
    }

    let aex = a[0] - e[0];
    let bex = b[0] - e[0];
    let cex = c[0] - e[0];
    let dex = d[0] - e[0];
    let aey = a[1] - e[1];
    let bey = b[1] - e[1];
    let cey = c[1] - e[1];
    let dey = d[1] - e[1];
    let aez = a[2] - e[2];
    let bez = b[2] - e[2];
    let cez = c[2] - e[2];
    let dez = d[2] - e[2];

    // Stage B: exact minors on shifted coordinates.
    let ab = minor2_xy([aex, aey], [bex, bey]);
    let bc = minor2_xy([bex, bey], [cex, cey]);
    let cd = minor2_xy([cex, cey], [dex, dey]);
    let da = minor2_xy([dex, dey], [aex, aey]);
    let ac = minor2_xy([aex, aey], [cex, cey]);
    let bd = minor2_xy([bex, bey], [dex, dey]);

    let build_triple = |m1: &[f64; 4],
                        z1: f64,
                        m2: &[f64; 4],
                        z2: f64,
                        m3: &[f64; 4],
                        z3: f64,
                        dst: &mut [f64; 24]| {
        let mut t1 = [0.0_f64; 8];
        let l1 = scale_expansion_zeroelim(m1, z1, &mut t1);

        let mut t2 = [0.0_f64; 8];
        let l2 = scale_expansion_zeroelim(m2, z2, &mut t2);

        let mut t3 = [0.0_f64; 8];
        let l3 = scale_expansion_zeroelim(m3, z3, &mut t3);

        let mut t12 = [0.0_f64; 16];
        let l12 = fast_expansion_sum_zeroelim(&t1[..l1], &t2[..l2], &mut t12);

        fast_expansion_sum_zeroelim(&t12[..l12], &t3[..l3], dst)
    };

    // bcd = bez*cd - cez*bd + dez*bc
    let mut bcd = [0.0_f64; 24];
    let bcd_len = build_triple(&cd, bez, &bd, -cez, &bc, dez, &mut bcd);

    // cda = cez*da + dez*ac + aez*cd
    let mut cda = [0.0_f64; 24];
    let cda_len = build_triple(&da, cez, &ac, dez, &cd, aez, &mut cda);

    // dab = dez*ab + aez*bd + bez*da
    let mut dab = [0.0_f64; 24];
    let dab_len = build_triple(&ab, dez, &bd, aez, &da, bez, &mut dab);

    // abc = aez*bc - bez*ac + cez*ab
    let mut abc = [0.0_f64; 24];
    let abc_len = build_triple(&bc, aez, &ac, -bez, &ab, cez, &mut abc);

    let mut term = [0.0_f64; 1152];
    let mut acc = [0.0_f64; 1152];
    let mut tmp = [0.0_f64; 2304];

    // -alift * bcd
    let mut acc_len = lift_3d_compressed(&bcd[..bcd_len], [aex, aey, aez], true, &mut acc);

    // +blift * cda
    let tlen = lift_3d_compressed(&cda[..cda_len], [bex, bey, bez], false, &mut term);
    let mlen = fast_expansion_sum_zeroelim(&acc[..acc_len], &term[..tlen], &mut tmp);
    acc_len = compress_in_place(&mut tmp[..mlen]);
    acc[..acc_len].copy_from_slice(&tmp[..acc_len]);

    // -clift * dab
    let tlen = lift_3d_compressed(&dab[..dab_len], [cex, cey, cez], true, &mut term);
    let mlen = fast_expansion_sum_zeroelim(&acc[..acc_len], &term[..tlen], &mut tmp);
    acc_len = compress_in_place(&mut tmp[..mlen]);
    acc[..acc_len].copy_from_slice(&tmp[..acc_len]);

    // +dlift * abc
    let tlen = lift_3d_compressed(&abc[..abc_len], [dex, dey, dez], false, &mut term);
    let mlen = fast_expansion_sum_zeroelim(&acc[..acc_len], &term[..tlen], &mut tmp);
    acc_len = compress_in_place(&mut tmp[..mlen]);
    acc[..acc_len].copy_from_slice(&tmp[..acc_len]);

    let det = estimate(&acc[..acc_len]);

    if !det.is_finite() {
        return insphere3d_exact_full(a, b, c, d, e);
    }

    let errbound_b = ISPERRBOUND_B * permanent;

    if det >= errbound_b || -det >= errbound_b {
        return det;
    }

    // If all 12 coordinate difference tails are zero, Stage B is already exact.
    if two_diff_tail(a[0], e[0], aex) == 0.0
        && two_diff_tail(b[0], e[0], bex) == 0.0
        && two_diff_tail(c[0], e[0], cex) == 0.0
        && two_diff_tail(d[0], e[0], dex) == 0.0
        && two_diff_tail(a[1], e[1], aey) == 0.0
        && two_diff_tail(b[1], e[1], bey) == 0.0
        && two_diff_tail(c[1], e[1], cey) == 0.0
        && two_diff_tail(d[1], e[1], dey) == 0.0
        && two_diff_tail(a[2], e[2], aez) == 0.0
        && two_diff_tail(b[2], e[2], bez) == 0.0
        && two_diff_tail(c[2], e[2], cez) == 0.0
        && two_diff_tail(d[2], e[2], dez) == 0.0
    {
        return normalize_zero(det);
    }

    // Stage D: exact 5×5 homogeneous determinant with power-of-two exponent centering.
    insphere3d_exact_full(a, b, c, d, e)
}

fn insphere3d_exact_full(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3], e: [f64; 3]) -> f64 {
    let coords = [
        a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], d[0], d[1], d[2], e[0], e[1], e[2],
    ];

    let Some(shift) = compute_homogeneous_shift(&coords, 180) else {
        return 0.0;
    };

    let s = |v: f64| if shift == 0 { v } else { scale_pow2(v, -shift) };
    let pa = [s(a[0]), s(a[1]), s(a[2])];
    let pb = [s(b[0]), s(b[1]), s(b[2])];
    let pc = [s(c[0]), s(c[1]), s(c[2])];
    let pd = [s(d[0]), s(d[1]), s(d[2])];
    let pe = [s(e[0]), s(e[1]), s(e[2])];

    let mut minor = [0.0_f64; 96];
    let mut term = [0.0_f64; 1152];
    let mut acc = [0.0_f64; 1152];
    let mut tmp = [0.0_f64; 2304];

    // -||a||^2 * orient3d(b, c, d, e)
    let mlen = orient3d_exact_expansion(pb, pc, pd, pe, &mut minor);
    let mut acc_len = lift_3d_compressed(&minor[..mlen], pa, true, &mut acc);

    // +||b||^2 * orient3d(a, c, d, e)
    let mlen = orient3d_exact_expansion(pa, pc, pd, pe, &mut minor);
    let tlen = lift_3d_compressed(&minor[..mlen], pb, false, &mut term);
    let sum_len = fast_expansion_sum_zeroelim(&acc[..acc_len], &term[..tlen], &mut tmp);
    acc_len = compress_in_place(&mut tmp[..sum_len]);
    acc[..acc_len].copy_from_slice(&tmp[..acc_len]);

    // -||c||^2 * orient3d(a, b, d, e)
    let mlen = orient3d_exact_expansion(pa, pb, pd, pe, &mut minor);
    let tlen = lift_3d_compressed(&minor[..mlen], pc, true, &mut term);
    let sum_len = fast_expansion_sum_zeroelim(&acc[..acc_len], &term[..tlen], &mut tmp);
    acc_len = compress_in_place(&mut tmp[..sum_len]);
    acc[..acc_len].copy_from_slice(&tmp[..acc_len]);

    // +||d||^2 * orient3d(a, b, c, e)
    let mlen = orient3d_exact_expansion(pa, pb, pc, pe, &mut minor);
    let tlen = lift_3d_compressed(&minor[..mlen], pd, false, &mut term);
    let sum_len = fast_expansion_sum_zeroelim(&acc[..acc_len], &term[..tlen], &mut tmp);
    acc_len = compress_in_place(&mut tmp[..sum_len]);
    acc[..acc_len].copy_from_slice(&tmp[..acc_len]);

    // -||e||^2 * orient3d(a, b, c, d)
    let mlen = orient3d_exact_expansion(pa, pb, pc, pd, &mut minor);
    let tlen = lift_3d_compressed(&minor[..mlen], pe, true, &mut term);
    let sum_len = fast_expansion_sum_zeroelim(&acc[..acc_len], &term[..tlen], &mut tmp);
    acc_len = compress_in_place(&mut tmp[..sum_len]);

    unscale_preserving_sign(tmp[acc_len - 1], shift.saturating_mul(5))
}

// ============================================================================
// Van Oosterom–Strackee Signed Solid Angle of a 3D Triangle (BEM / PEEC)
// ============================================================================

#[inline]
fn dd_diff(a: f64, b: f64) -> DoubleDouble {
    DoubleDouble::from(a) - DoubleDouble::from(b)
}

#[inline]
fn dd_dot3(u: [DoubleDouble; 3], v: [DoubleDouble; 3]) -> DoubleDouble {
    u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
}

#[inline]
fn dd_cross3(u: [DoubleDouble; 3], v: [DoubleDouble; 3]) -> [DoubleDouble; 3] {
    [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ]
}

/// Signed solid angle `Ω ∈ [-2π, 2π]` subtended by triangle `(a, b, c)` as seen
/// from observation point `p`, computed via the Van Oosterom–Strackee (1983)
/// formula with exact [`orient3d_exact`] numerator sign and `DoubleDouble`
/// cancellation-safe denominator evaluation.
///
/// - Positive when `orient3d_exact(a, b, c, p) > 0.0` (e.g. `p = (0, 0, 0)`
///   observing `(1, 0, 0), (0, 1, 0), (0, 0, 1)` yields `+π/2`).
/// - Returns `0.0` when `p` is strictly coplanar with `(a, b, c)` or coincides
///   with a vertex.
///
/// # Examples
///
/// ```
#[cfg_attr(any(doc, doctest), doc = "use broomstick_exact::triangle_solid_angle;")]
#[cfg_attr(
    not(any(doc, doctest)),
    doc = "use broomstick::exact::triangle_solid_angle;"
)]
///
/// let omega = triangle_solid_angle(
///     [0.0, 0.0, 0.0],
///     [1.0, 0.0, 0.0],
///     [0.0, 1.0, 0.0],
///     [0.0, 0.0, 1.0],
/// );
/// assert!((omega - core::f64::consts::FRAC_PI_2).abs() < 1e-15);
/// ```
#[inline]
#[must_use]
pub fn triangle_solid_angle(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    // Exact coplanarity & sign determination via Shewchuk's orient3d_exact.
    let det_exact = orient3d_exact(a, b, c, p);

    if det_exact == 0.0 || !det_exact.is_finite() {
        return 0.0;
    }

    // Build exact shifted edge vectors `r_i = v_i - p` in DoubleDouble.
    let ra_raw = [
        dd_diff(a[0], p[0]),
        dd_diff(a[1], p[1]),
        dd_diff(a[2], p[2]),
    ];
    let rb_raw = [
        dd_diff(b[0], p[0]),
        dd_diff(b[1], p[1]),
        dd_diff(b[2], p[2]),
    ];
    let rc_raw = [
        dd_diff(c[0], p[0]),
        dd_diff(c[1], p[1]),
        dd_diff(c[2], p[2]),
    ];

    let max_coord = |v: [DoubleDouble; 3]| {
        v[0].abs()
            .rounded()
            .max(v[1].abs().rounded())
            .max(v[2].abs().rounded())
    };

    let ma = max_coord(ra_raw);
    let mb = max_coord(rb_raw);
    let mc = max_coord(rc_raw);

    if ma == 0.0 || mb == 0.0 || mc == 0.0 {
        return 0.0;
    }

    // Overflow/underflow-safe exact power-of-two scaling per ray vector.
    let (_, ea) = decompose(ma);
    let (_, eb) = decompose(mb);
    let (_, ec) = decompose(mc);

    let shift_vec =
        |v: [DoubleDouble; 3], s: i32| [v[0].shifted(s), v[1].shifted(s), v[2].shifted(s)];
    let ra_s = shift_vec(ra_raw, -ea);
    let rb_s = shift_vec(rb_raw, -eb);
    let rc_s = shift_vec(rc_raw, -ec);

    let norm_a = dd_dot3(ra_s, ra_s).sqrt();
    let norm_b = dd_dot3(rb_s, rb_s).sqrt();
    let norm_c = dd_dot3(rc_s, rc_s).sqrt();

    if norm_a.is_zero() || norm_b.is_zero() || norm_c.is_zero() {
        return 0.0;
    }

    let inv_a = DoubleDouble::from(1.0) / norm_a;
    let inv_b = DoubleDouble::from(1.0) / norm_b;
    let inv_c = DoubleDouble::from(1.0) / norm_c;

    let ua = [ra_s[0] * inv_a, ra_s[1] * inv_a, ra_s[2] * inv_a];
    let ub = [rb_s[0] * inv_b, rb_s[1] * inv_b, rb_s[2] * inv_b];
    let uc = [rc_s[0] * inv_c, rc_s[1] * inv_c, rc_s[2] * inv_c];

    // Cancellation-safe Van Oosterom–Strackee denominator in ~106-bit DoubleDouble.
    let den_dd = DoubleDouble::from(1.0) + dd_dot3(ua, ub) + dd_dot3(ub, uc) + dd_dot3(uc, ua);
    let den = den_dd.rounded();

    // Compute the numerator magnitude directly from the already-normalized unit
    // rays so extreme coordinate scales (e.g. 1e200 or 1e-200) never overflow or
    // underflow; `det_exact` enforces exact coplanarity and sign parity.
    let num_dd = dd_dot3(ua, dd_cross3(ub, uc));
    let mut num = num_dd.rounded();

    // Guarantee exact numerator sign parity with `orient3d_exact` even near coplanarity.
    if num == 0.0 || (num > 0.0) != (det_exact > 0.0) {
        num = f64::MIN_POSITIVE.copysign(det_exact);
    }

    2.0 * Float::atan2(num, den)
}

/// Exact-sign 3D vector-direction orientation determinant `det([b - a, c - a, dir])`.
///
/// Useful for exact ray-triangle, facet-extrusion, and directional visibility tests
/// without subtracting `a` from `dir`. Uses an adaptive IEEE-754 fast filter falling
/// back to zero-allocation Shewchuk expansions on near-degenerate configurations.
#[inline]
#[must_use]
pub fn orient3d_vec_exact(a: [f64; 3], b: [f64; 3], c: [f64; 3], dir: [f64; 3]) -> f64 {
    let adx = b[0] - a[0];
    let bdx = c[0] - a[0];
    let cdx = dir[0];

    let ady = b[1] - a[1];
    let bdy = c[1] - a[1];
    let cdy = dir[1];

    let adz = b[2] - a[2];
    let bdz = c[2] - a[2];
    let cdz = dir[2];

    let bdxcdy = bdx * cdy;
    let cdxbdy = cdx * bdy;
    let cdxady = cdx * ady;
    let adxcdy = adx * cdy;
    let adxbdy = adx * bdy;
    let bdxady = bdx * ady;

    let prod_ok =
        |p: f64, x: f64, y: f64| p.is_finite() && (p.abs() >= 1e-290 || x == 0.0 || y == 0.0);
    let prods_ok = prod_ok(bdxcdy, bdx, cdy)
        && prod_ok(cdxbdy, cdx, bdy)
        && prod_ok(cdxady, cdx, ady)
        && prod_ok(adxcdy, adx, cdy)
        && prod_ok(adxbdy, adx, bdy)
        && prod_ok(bdxady, bdx, ady);

    let det = adz * (bdxcdy - cdxbdy) + bdz * (cdxady - adxcdy) + cdz * (adxbdy - bdxady);
    let permanent = (bdxcdy.abs() + cdxbdy.abs()) * adz.abs()
        + (cdxady.abs() + adxcdy.abs()) * bdz.abs()
        + (adxbdy.abs() + bdxady.abs()) * cdz.abs();

    if prods_ok
        && det.is_finite()
        && permanent.is_finite()
        && permanent > 1e-250
        && det.abs() > O3DERRBOUND_A * permanent
    {
        return normalize_zero(det);
    }

    orient3d_vec_exact_slow(a, b, c, dir)
}

#[cold]
#[inline(never)]
fn orient3d_vec_exact_slow(a: [f64; 3], b: [f64; 3], c: [f64; 3], dir: [f64; 3]) -> f64 {
    for v in [a, b, c, dir] {
        for coord in v {
            if !coord.is_finite() {
                return f64::NAN;
            }
        }
    }

    // Scale vertex coordinates and direction vector by independent powers of two
    // so extreme mixed scales (e.g. `1e-200` vertices with `1e200` `dir`) never
    // underflow to zero before exact expansion evaluation.
    let v_coords = [a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]];

    let Some(shift_v) = compute_homogeneous_shift(&v_coords, 200) else {
        return 0.0;
    };

    let Some(shift_d) = compute_homogeneous_shift(&dir, 200) else {
        return 0.0;
    };

    let scale_vec = |v: [f64; 3], shift: i32| {
        if shift == 0 {
            v
        } else {
            [
                scale_pow2(v[0], -shift),
                scale_pow2(v[1], -shift),
                scale_pow2(v[2], -shift),
            ]
        }
    };

    let a = scale_vec(a, shift_v);
    let b = scale_vec(b, shift_v);
    let c = scale_vec(c, shift_v);
    let dir = scale_vec(dir, shift_d);

    let (adx, adxtail) = crate::expansion::two_diff(b[0], a[0]);
    let (ady, adytail) = crate::expansion::two_diff(b[1], a[1]);
    let (adz, adztail) = crate::expansion::two_diff(b[2], a[2]);

    let (bdx, bdxtail) = crate::expansion::two_diff(c[0], a[0]);
    let (bdy, bdytail) = crate::expansion::two_diff(c[1], a[1]);
    let (bdz, bdztail) = crate::expansion::two_diff(c[2], a[2]);

    let det2_pair = |x0: f64, x1: f64, y0: f64, y1: f64, u0: f64, u1: f64, v0: f64, v1: f64| {
        let mut p = [0.0_f64; 16];
        let mut np = 0;

        for (xa, vb) in [(x0, v0), (x0, v1), (x1, v0), (x1, v1)] {
            if xa != 0.0 && vb != 0.0 {
                let (hi, lo) = two_prod(xa, vb);
                let mut tmp = [0.0_f64; 16];
                let n = fast_expansion_sum_zeroelim(&p[..np], &[lo, hi], &mut tmp);
                p[..n].copy_from_slice(&tmp[..n]);
                np = n;
            }
        }

        for (ya, ub) in [(y0, u0), (y0, u1), (y1, u0), (y1, u1)] {
            if ya != 0.0 && ub != 0.0 {
                let (hi, lo) = two_prod(ya, ub);
                let mut tmp = [0.0_f64; 16];
                let n = fast_expansion_sum_zeroelim(&p[..np], &[-lo, -hi], &mut tmp);
                p[..n].copy_from_slice(&tmp[..n]);
                np = n;
            }
        }

        np = compress_in_place(&mut p[..np]);
        (p, np)
    };

    let (m0, n0) = det2_pair(ady, adytail, adz, adztail, bdy, bdytail, bdz, bdztail);
    let (m1, n1) = det2_pair(adz, adztail, adx, adxtail, bdz, bdztail, bdx, bdxtail);
    let (m2, n2) = det2_pair(adx, adxtail, ady, adytail, bdx, bdxtail, bdy, bdytail);

    let mut t0 = [0.0_f64; 32];
    let nt0 = scale_expansion_zeroelim(&m0[..n0], dir[0], &mut t0);

    let mut t1 = [0.0_f64; 32];
    let nt1 = scale_expansion_zeroelim(&m1[..n1], dir[1], &mut t1);

    let mut t2 = [0.0_f64; 32];
    let nt2 = scale_expansion_zeroelim(&m2[..n2], dir[2], &mut t2);

    let mut s01 = [0.0_f64; 64];
    let ns01 = fast_expansion_sum_zeroelim(&t0[..nt0], &t1[..nt1], &mut s01);

    let mut total = [0.0_f64; 96];
    let ntot = fast_expansion_sum_zeroelim(&s01[..ns01], &t2[..nt2], &mut total);
    let ntot = compress_in_place(&mut total[..ntot]);

    if ntot == 0 {
        0.0
    } else {
        let exp_delta = shift_v.saturating_mul(2).saturating_add(shift_d);
        unscale_preserving_sign(total[ntot - 1], exp_delta)
    }
}

/// Exact-sign 3D shifted dot product `(p - a) · dir`.
///
/// Uses an IEEE-754 fast filter falling back to exact Shewchuk expansions so
/// exact half-space, Gabriel sphere, and dihedral projection tests never lose
/// sign accuracy under near-orthogonality.
#[inline]
#[must_use]
pub fn dot_diff_exact(p: [f64; 3], a: [f64; 3], dir: [f64; 3]) -> f64 {
    let dx = p[0] - a[0];
    let dy = p[1] - a[1];
    let dz = p[2] - a[2];

    let px = dx * dir[0];
    let py = dy * dir[1];
    let pz = dz * dir[2];

    let prod_ok =
        |pr: f64, x: f64, y: f64| pr.is_finite() && (pr.abs() >= 1e-290 || x == 0.0 || y == 0.0);
    let prods_ok = prod_ok(px, dx, dir[0]) && prod_ok(py, dy, dir[1]) && prod_ok(pz, dz, dir[2]);

    let sum = px + py + pz;
    let abs_sum = px.abs() + py.abs() + pz.abs();

    if prods_ok
        && sum.is_finite()
        && abs_sum.is_finite()
        && abs_sum > 1e-250
        && sum.abs() > O3DERRBOUND_A * abs_sum
    {
        return normalize_zero(sum);
    }

    dot_diff_exact_slow(p, a, dir)
}

#[cold]
#[inline(never)]
fn dot_diff_exact_slow(p: [f64; 3], a: [f64; 3], dir: [f64; 3]) -> f64 {
    for v in [p, a, dir] {
        for coord in v {
            if !coord.is_finite() {
                return f64::NAN;
            }
        }
    }

    // Scale point coordinates and direction vector independently so extreme
    // mixed scales (e.g. `1e-200` points with `1e200` `dir`) never underflow.
    let v_coords = [p[0], p[1], p[2], a[0], a[1], a[2]];

    let Some(shift_v) = compute_homogeneous_shift(&v_coords, 250) else {
        return 0.0;
    };

    let Some(shift_d) = compute_homogeneous_shift(&dir, 250) else {
        return 0.0;
    };

    let scale_vec = |v: [f64; 3], shift: i32| {
        if shift == 0 {
            v
        } else {
            [
                scale_pow2(v[0], -shift),
                scale_pow2(v[1], -shift),
                scale_pow2(v[2], -shift),
            ]
        }
    };

    let p = scale_vec(p, shift_v);
    let a = scale_vec(a, shift_v);
    let dir = scale_vec(dir, shift_d);

    let (dx, dxt) = crate::expansion::two_diff(p[0], a[0]);
    let (dy, dyt) = crate::expansion::two_diff(p[1], a[1]);
    let (dz, dzt) = crate::expansion::two_diff(p[2], a[2]);

    let mut t0 = [0.0_f64; 4];
    let nt0 = scale_expansion_zeroelim(&[dxt, dx], dir[0], &mut t0);

    let mut t1 = [0.0_f64; 4];
    let nt1 = scale_expansion_zeroelim(&[dyt, dy], dir[1], &mut t1);

    let mut t2 = [0.0_f64; 4];
    let nt2 = scale_expansion_zeroelim(&[dzt, dz], dir[2], &mut t2);

    let mut s01 = [0.0_f64; 8];
    let ns01 = fast_expansion_sum_zeroelim(&t0[..nt0], &t1[..nt1], &mut s01);

    let mut total = [0.0_f64; 12];
    let ntot = fast_expansion_sum_zeroelim(&s01[..ns01], &t2[..nt2], &mut total);
    let ntot = compress_in_place(&mut total[..ntot]);

    if ntot == 0 {
        0.0
    } else {
        unscale_preserving_sign(total[ntot - 1], shift_v.saturating_add(shift_d))
    }
}

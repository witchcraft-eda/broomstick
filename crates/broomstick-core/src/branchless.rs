//! Tier-1 branchless real arithmetic trait (`BranchlessReal`) and lane masks (`BranchlessMask`).
//!
//! Designed for write-once compact-model and numerical kernels that execute identically across:
//! - scalar floating-point types (`f32`, `f64`),
//! - high-precision compensated arithmetic (`DoubleDouble`),
//! - width-agnostic SIMD register vectors (`F64x2`, `F64x4`, `F64x8`, `F32x4`, `F32x8`, `F32x16`),
//! - forward-mode AD (`Dual<V, V>`, including SIMD-vectorized `Dual<F64x4>`), and
//! - reverse-mode Wengert-tape AD (`RevVar<'t, 'a, F>` — enabled by omitting any `'static` bound).
//!
//! Scalar `f32` and `f64` implementations delegate directly to [`crate::math`] so that
//! scalar, portable, and hardware SIMD evaluations are cross-ISA deterministic and
//! bit-for-bit identical (`<= 1 ULP`).
//!
//! Interval, affine, and Taylor-model enclosures (Tier-2 verified arithmetic) intentionally
//! stay on [`crate::smooth`] rather than implementing [`BranchlessReal`].

use core::ops::{Add, BitAnd, BitOr, BitXor, Div, Mul, Neg, Not, Sub};

use crate::compensated::DoubleDouble;
use crate::{Arithmetic, One, Zero, math};

const EXP_LIMIT_F64: f64 = 708.0;
const EXP_LIMIT_F32: f32 = 87.0;
const HYPOT_LO_F64: f64 = f64::from_bits((1023 - 450) << 52);
const HYPOT_HI_F64: f64 = f64::from_bits((1023 + 450) << 52);
const HYPOT_LO_F32: f32 = f32::from_bits((127 - 50) << 23);
const HYPOT_HI_F32: f32 = f32::from_bits((127 + 50) << 23);

/// Lane-wise boolean mask produced by [`BranchlessReal`] comparisons and consumed by
/// [`BranchlessReal::select`].
///
/// Implemented for `bool` (scalar, [`DoubleDouble`], `RevVar`) and for every SIMD
/// lane mask type in `broomstick-simd`.
pub trait BranchlessMask:
    Copy + BitAnd<Output = Self> + BitOr<Output = Self> + BitXor<Output = Self> + Not<Output = Self>
{
    /// Returns `true` if and only if every lane in the mask is active (`true`).
    fn all(self) -> bool;

    /// Returns `true` if and only if at least one lane in the mask is active (`true`).
    fn any(self) -> bool;
}

impl BranchlessMask for bool {
    #[inline(always)]
    fn all(self) -> bool {
        self
    }

    #[inline(always)]
    fn any(self) -> bool {
        self
    }
}

/// Tier-1 branchless real arithmetic for scalar, SIMD, and automatic-differentiation types.
///
/// Intentionally has **no `'static` bound** so borrowed reverse-mode AD variables
/// (`RevVar<'t, 'a, F>`) implement it directly without lifetime friction.
pub trait BranchlessReal:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// Lane-wise boolean mask produced by comparisons and consumed by [`Self::select`].
    type Mask: BranchlessMask;

    /// Lift a scalar `f64` constant into the lane width and AD context of `self`.
    fn constant_like(self, x: f64) -> Self;

    /// Lift `0.0` into the lane width and AD context of `self`.
    #[inline]
    fn zero_like(self) -> Self {
        self.constant_like(0.0)
    }

    /// Lift `1.0` into the lane width and AD context of `self`.
    #[inline]
    fn one_like(self) -> Self {
        self.constant_like(1.0)
    }

    /// Fused multiply-add `self * a + b` with single rounding where supported.
    fn mul_add(self, a: Self, b: Self) -> Self;

    /// Lane-wise ordered less-than comparison (`self < rhs`; `false` on `NaN`).
    fn lt(self, rhs: Self) -> Self::Mask;

    /// Lane-wise ordered less-than-or-equal comparison (`self <= rhs`; `false` on `NaN`).
    fn le(self, rhs: Self) -> Self::Mask;

    /// Lane-wise ordered greater-than comparison (`self > rhs`; `false` on `NaN`).
    fn gt(self, rhs: Self) -> Self::Mask;

    /// Lane-wise ordered greater-than-or-equal comparison (`self >= rhs`; `false` on `NaN`).
    fn ge(self, rhs: Self) -> Self::Mask;

    /// Lane-wise branchless select: returns `if_true` where `mask` is active and `if_false` otherwise.
    fn select(mask: Self::Mask, if_true: Self, if_false: Self) -> Self;

    /// Lane-wise absolute value `|self|`.
    fn abs(self) -> Self;

    /// Lane-wise minimum, ignoring a single `NaN` and preferring `-0.0` over `+0.0`.
    fn min(self, rhs: Self) -> Self;

    /// Lane-wise maximum, ignoring a single `NaN` and preferring `+0.0` over `-0.0`.
    fn max(self, rhs: Self) -> Self;

    /// Lane-wise clamp to `[lo, hi]`, preserving `NaN` in `self`.
    #[inline]
    fn clamp(self, lo: Self, hi: Self) -> Self {
        Self::select(self.lt(lo), lo, Self::select(self.gt(hi), hi, self))
    }

    /// Lane-wise square root `sqrt(self)`.
    fn sqrt(self) -> Self;

    /// Lane-wise multiplicative reciprocal `1 / self`.
    fn recip(self) -> Self;

    /// Lane-wise natural exponential `exp(self)`.
    fn exp(self) -> Self;

    /// Lane-wise `exp(self) - 1`, accurate near zero.
    fn exp_m1(self) -> Self;

    /// Lane-wise natural logarithm `ln(self)`.
    fn ln(self) -> Self;

    /// Lane-wise `ln(1 + self)`, accurate near zero.
    fn ln_1p(self) -> Self;

    /// Lane-wise hyperbolic tangent `tanh(self)`.
    fn tanh(self) -> Self;

    /// Lane-wise simultaneous `(sin(self), cos(self))` in radians.
    fn sin_cos(self) -> (Self, Self);

    /// Lane-wise sine `sin(self)` in radians.
    #[inline]
    fn sin(self) -> Self {
        self.sin_cos().0
    }

    /// Lane-wise cosine `cos(self)` in radians.
    #[inline]
    fn cos(self) -> Self {
        self.sin_cos().1
    }

    /// $C^2$ overflow-capped SPICE exponential matching [`crate::smooth::smooth_exp_lim`]:
    /// equals `exp(x)` for `x <= x_max` and transitions smoothly to the linear-asymptotic
    /// branch $e^{x_{\max}}\bigl(1 + d + \frac{d^2}{2(1 + d)}\bigr)$ for `d = x - x_max > 0`.
    #[inline]
    fn limexp(self, x_max: f64) -> Self {
        self.limexp_with_deriv(x_max).0
    }

    /// Simultaneous `(limexp(x, x_max), d/dx limexp(x, x_max))` sharing one exponential evaluation.
    #[inline]
    fn limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
        let xmax = self.constant_like(x_max);
        let zero = self.zero_like();
        let one = self.one_like();
        let half = self.constant_like(0.5);
        let three_halves = self.constant_like(1.5);

        let in_exp = self.le(xmax);
        let x_clamped = Self::select(in_exp, self, xmax);
        let e_clamped = x_clamped.exp();

        let d = Self::select(in_exp, zero, self - xmax);
        let p = one + d;
        let inv_p = p.recip();
        let frac = d / p;
        let poly_val = (half * d).mul_add(frac, p);
        let poly_der = (-half).mul_add(inv_p * inv_p, three_halves);

        let val = Self::select(in_exp, e_clamped, e_clamped * poly_val);
        let der = Self::select(in_exp, e_clamped, e_clamped * poly_der);

        (val, der)
    }

    /// Overflow-safe softplus `ln(1 + exp(self)) = max(x, 0) + ln_1p(exp(-|x|))`.
    #[inline]
    fn softplus(self) -> Self {
        self.softplus_sigmoid().0
    }

    /// Overflow-safe logistic sigmoid `1 / (1 + exp(-self))`.
    #[inline]
    fn sigmoid(self) -> Self {
        self.softplus_sigmoid().1
    }

    /// Simultaneous `(softplus(self), sigmoid(self))` sharing one exponential evaluation.
    #[inline]
    fn softplus_sigmoid(self) -> (Self, Self) {
        let zero = self.zero_like();
        let one = self.one_like();
        let ax = self.abs();
        let e = (-ax).exp();
        let ln_term = e.ln_1p();
        let pos = self.ge(zero);

        let sp = Self::select(pos, self, zero) + ln_term;
        let sig = Self::select(pos, one, e) / (one + e);

        (sp, sig)
    }

    /// Overflow-safe $C^\infty$ smooth absolute value $\sqrt{x^2 + \varepsilon^2}$.
    #[inline]
    fn smooth_abs(self, eps: f64) -> Self {
        let ax = self.abs();
        let ae = self.constant_like(eps.abs());
        let zero = self.zero_like();
        let one = self.one_like();
        let inf = self.constant_like(f64::INFINITY);

        let scale = ax.max(ae);
        let is_zero = scale.le(zero);
        let is_inf = ax.ge(inf) | ae.ge(inf);
        let safe_scale = Self::select(is_zero | is_inf, one, scale);
        let inv = safe_scale.recip();
        let xs = self * inv;
        let es = ae * inv;
        let raw = xs.mul_add(xs, es * es).sqrt() * safe_scale;

        Self::select(is_inf, inf, Self::select(is_zero, zero, raw))
    }

    /// Cancellation-free $C^\infty$ hyperbolic smooth maximum
    /// $\frac{1}{2}\bigl(a + b + \sqrt{(a - b)^2 + \varepsilon^2}\bigr)$.
    #[inline]
    fn smooth_max(self, rhs: Self, eps: f64) -> Self {
        let ae = self.constant_like(eps.abs());
        let zero = self.zero_like();
        let one = self.one_like();
        let half = self.constant_like(0.5);

        let d = self - rhs;
        let r = d.smooth_abs(eps);
        let denom = r + d.abs();
        let zero_denom = denom.le(zero);
        let safe_denom = Self::select(zero_denom, one, denom);
        let offset = Self::select(zero_denom, zero, (half * ae) * (ae / safe_denom));
        let base = Self::select(self.ge(rhs), self, rhs);

        base + offset
    }

    /// Cancellation-free $C^\infty$ hyperbolic smooth minimum
    /// $\frac{1}{2}\bigl(a + b - \sqrt{(a - b)^2 + \varepsilon^2}\bigr)$.
    #[inline]
    fn smooth_min(self, rhs: Self, eps: f64) -> Self {
        let ae = self.constant_like(eps.abs());
        let zero = self.zero_like();
        let one = self.one_like();
        let half = self.constant_like(0.5);

        let d = self - rhs;
        let r = d.smooth_abs(eps);
        let denom = r + d.abs();
        let zero_denom = denom.le(zero);
        let safe_denom = Self::select(zero_denom, one, denom);
        let offset = Self::select(zero_denom, zero, (half * ae) * (ae / safe_denom));
        let base = Self::select(self.le(rhs), self, rhs);

        base - offset
    }

    /// $C^\infty$ smooth clamp `self.smooth_max(lo, eps).smooth_min(hi, eps)`.
    #[inline]
    fn smooth_clamp(self, lo: Self, hi: Self, eps: f64) -> Self {
        self.smooth_max(lo, eps).smooth_min(hi, eps)
    }
}

#[inline(always)]
fn min_num_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        if b.is_nan() { f64::NAN } else { b }
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        f64::from_bits(a.to_bits() | b.to_bits())
    } else if a < b {
        a
    } else {
        b
    }
}

#[inline(always)]
fn max_num_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        if b.is_nan() { f64::NAN } else { b }
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        f64::from_bits(a.to_bits() & b.to_bits())
    } else if a > b {
        a
    } else {
        b
    }
}

#[inline(always)]
fn min_num_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        if b.is_nan() { f32::NAN } else { b }
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        f32::from_bits(a.to_bits() | b.to_bits())
    } else if a < b {
        a
    } else {
        b
    }
}

#[inline(always)]
fn max_num_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        if b.is_nan() { f32::NAN } else { b }
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        f32::from_bits(a.to_bits() & b.to_bits())
    } else if a > b {
        a
    } else {
        b
    }
}

#[inline]
fn limexp_with_deriv_f64(x: f64, x_max: f64) -> (f64, f64) {
    if x.is_nan() || x_max.is_nan() {
        return (f64::NAN, f64::NAN);
    }

    if x <= x_max {
        let e = math::exp_f64(x);
        return (e, e);
    }

    let em = DoubleDouble::from(x_max).exp();
    let em_hi = em.rounded();
    let em_lo = em.lo();

    if x.is_infinite() {
        let der = Arithmetic::mul_add(em_hi, 1.5, em_lo * 1.5);
        return (f64::INFINITY, der);
    }

    let d = x - x_max;

    if d.is_infinite() {
        let der = Arithmetic::mul_add(em_hi, 1.5, em_lo * 1.5);
        return (f64::INFINITY, der);
    }

    let p = 1.0 + d;
    let frac = d / p;
    let poly_val = Arithmetic::mul_add(0.5 * d, frac, p);
    let inv_p = 1.0 / p;
    let poly_der = Arithmetic::mul_add(-0.5, inv_p * inv_p, 1.5);

    (
        Arithmetic::mul_add(em_hi, poly_val, em_lo * poly_val),
        Arithmetic::mul_add(em_hi, poly_der, em_lo * poly_der),
    )
}

#[inline]
fn limexp_with_deriv_f32(x: f32, x_max: f64) -> (f32, f32) {
    let xm = x_max as f32;

    if !xm.is_finite() || xm.abs() > EXP_LIMIT_F32 || !(-EXP_LIMIT_F32..=f32::MAX).contains(&x) {
        let (v, d) = limexp_with_deriv_f64(f64::from(x), f64::from(xm));
        return (v as f32, d as f32);
    }

    if x <= xm {
        let e = math::exp_f32(x);
        return (e, e);
    }

    let em = math::exp_f32(xm);
    let d = x - xm;
    let p = 1.0_f32 + d;
    let frac = d / p;
    let inv_p = 1.0_f32 / p;
    let poly_val = Arithmetic::mul_add(0.5_f32 * d, frac, p);
    let poly_der = Arithmetic::mul_add(-0.5_f32, inv_p * inv_p, 1.5_f32);

    (em * poly_val, em * poly_der)
}

#[inline]
fn softplus_sigmoid_f64(x: f64) -> (f64, f64) {
    let ax = x.abs();

    if ax <= EXP_LIMIT_F64 {
        let (e_hi, e_lo) = math::exp_core_hi_lo_f64(-ax);
        let ln_term = math::ln_1p_f64(e_hi);
        let pos = x >= 0.0;
        let sp = (if pos { x } else { 0.0 }) + ln_term;

        let d_hi = 1.0 + e_hi;
        let d_lo = ((1.0 - d_hi) + e_hi) + e_lo;
        let num_hi = if pos { 1.0 } else { e_hi };
        let num_lo = if pos { 0.0 } else { e_lo };
        let q = num_hi / d_hi;
        let rem = Arithmetic::mul_add(-q, d_hi, num_hi) + Arithmetic::mul_add(-q, d_lo, num_lo);
        let sig = q + rem / d_hi;

        return (sp, sig);
    }

    if x.is_nan() {
        return (f64::NAN, f64::NAN);
    }

    if x > 0.0 {
        (x, 1.0)
    } else {
        let e = math::exp_f64(x);
        (e, e)
    }
}

#[inline]
fn softplus_sigmoid_f32(x: f32) -> (f32, f32) {
    let ax = x.abs();

    if ax <= EXP_LIMIT_F32 {
        let (e_hi, e_lo) = math::exp_core_hi_lo_f32(-ax);
        let ln_term = math::ln_1p_f32(e_hi);
        let pos = x >= 0.0_f32;
        let sp = (if pos { x } else { 0.0_f32 }) + ln_term;

        let d_hi = 1.0_f32 + e_hi;
        let d_lo = ((1.0_f32 - d_hi) + e_hi) + e_lo;
        let num_hi = if pos { 1.0_f32 } else { e_hi };
        let num_lo = if pos { 0.0_f32 } else { e_lo };
        let q = num_hi / d_hi;
        let rem = Arithmetic::mul_add(-q, d_hi, num_hi) + Arithmetic::mul_add(-q, d_lo, num_lo);
        let sig = q + rem / d_hi;

        return (sp, sig);
    }

    let (sp, sig) = softplus_sigmoid_f64(f64::from(x));

    (sp as f32, sig as f32)
}

#[inline]
fn smooth_abs_f64(x: f64, eps: f64) -> f64 {
    let ax = f64::from_bits(x.to_bits() & !(1_u64 << 63));
    let ae = f64::from_bits(eps.to_bits() & !(1_u64 << 63));
    let (hi, lo) = if ax >= ae { (ax, ae) } else { (ae, ax) };

    if (HYPOT_LO_F64..=HYPOT_HI_F64).contains(&hi) && lo <= HYPOT_HI_F64 {
        let h2 = hi * hi;
        let h2_err = Arithmetic::mul_add(hi, hi, -h2);
        let l2 = lo * lo;
        let l2_err = Arithmetic::mul_add(lo, lo, -l2);
        let sum = h2 + l2;
        let sum_err = ((h2 - sum) + l2) + (h2_err + l2_err);
        let s = math::sqrt_f64(sum);
        let rem = Arithmetic::mul_add(-s, s, sum) + sum_err;

        return s + rem / (s + s);
    }

    math::hypot_f64(x, eps)
}

#[inline]
fn smooth_abs_f32(x: f32, eps: f64) -> f32 {
    let eps32 = eps as f32;
    let ax = f32::from_bits(x.to_bits() & !(1_u32 << 31));
    let ae = f32::from_bits(eps32.to_bits() & !(1_u32 << 31));
    let (hi, lo) = if ax >= ae { (ax, ae) } else { (ae, ax) };

    if (HYPOT_LO_F32..=HYPOT_HI_F32).contains(&hi) && lo <= HYPOT_HI_F32 {
        let h2 = hi * hi;
        let h2_err = Arithmetic::mul_add(hi, hi, -h2);
        let l2 = lo * lo;
        let l2_err = Arithmetic::mul_add(lo, lo, -l2);
        let sum = h2 + l2;
        let sum_err = ((h2 - sum) + l2) + (h2_err + l2_err);
        let s = math::sqrt_f32(sum);
        let rem = Arithmetic::mul_add(-s, s, sum) + sum_err;

        return s + rem / (s + s);
    }

    math::hypot_f32(x, eps32)
}

impl BranchlessReal for f64 {
    type Mask = bool;

    #[inline(always)]
    fn constant_like(self, x: f64) -> Self {
        x
    }

    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        Arithmetic::mul_add(self, a, b)
    }

    #[inline(always)]
    fn lt(self, rhs: Self) -> bool {
        self < rhs
    }

    #[inline(always)]
    fn le(self, rhs: Self) -> bool {
        self <= rhs
    }

    #[inline(always)]
    fn gt(self, rhs: Self) -> bool {
        self > rhs
    }

    #[inline(always)]
    fn ge(self, rhs: Self) -> bool {
        self >= rhs
    }

    #[inline(always)]
    fn select(mask: bool, if_true: Self, if_false: Self) -> Self {
        if mask { if_true } else { if_false }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        f64::from_bits(self.to_bits() & !(1_u64 << 63))
    }

    #[inline(always)]
    fn min(self, rhs: Self) -> Self {
        min_num_f64(self, rhs)
    }

    #[inline(always)]
    fn max(self, rhs: Self) -> Self {
        max_num_f64(self, rhs)
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        math::sqrt_f64(self)
    }

    #[inline(always)]
    fn recip(self) -> Self {
        1.0 / self
    }

    #[inline]
    fn exp(self) -> Self {
        math::exp_f64(self)
    }

    #[inline]
    fn exp_m1(self) -> Self {
        math::expm1_f64(self)
    }

    #[inline]
    fn ln(self) -> Self {
        math::ln_f64(self)
    }

    #[inline]
    fn ln_1p(self) -> Self {
        math::ln_1p_f64(self)
    }

    #[inline]
    fn tanh(self) -> Self {
        math::tanh_f64(self)
    }

    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        math::sin_cos_f64(self)
    }

    #[inline]
    fn limexp(self, x_max: f64) -> Self {
        math::limexp_f64(self, x_max)
    }

    #[inline]
    fn limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
        limexp_with_deriv_f64(self, x_max)
    }

    #[inline]
    fn softplus(self) -> Self {
        math::softplus_f64(self)
    }

    #[inline]
    fn sigmoid(self) -> Self {
        softplus_sigmoid_f64(self).1
    }

    #[inline]
    fn softplus_sigmoid(self) -> (Self, Self) {
        softplus_sigmoid_f64(self)
    }

    #[inline]
    fn smooth_abs(self, eps: f64) -> Self {
        smooth_abs_f64(self, eps)
    }
}

impl BranchlessReal for f32 {
    type Mask = bool;

    #[inline(always)]
    fn constant_like(self, x: f64) -> Self {
        x as f32
    }

    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        Arithmetic::mul_add(self, a, b)
    }

    #[inline(always)]
    fn lt(self, rhs: Self) -> bool {
        self < rhs
    }

    #[inline(always)]
    fn le(self, rhs: Self) -> bool {
        self <= rhs
    }

    #[inline(always)]
    fn gt(self, rhs: Self) -> bool {
        self > rhs
    }

    #[inline(always)]
    fn ge(self, rhs: Self) -> bool {
        self >= rhs
    }

    #[inline(always)]
    fn select(mask: bool, if_true: Self, if_false: Self) -> Self {
        if mask { if_true } else { if_false }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        f32::from_bits(self.to_bits() & !(1_u32 << 31))
    }

    #[inline(always)]
    fn min(self, rhs: Self) -> Self {
        min_num_f32(self, rhs)
    }

    #[inline(always)]
    fn max(self, rhs: Self) -> Self {
        max_num_f32(self, rhs)
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        math::sqrt_f32(self)
    }

    #[inline(always)]
    fn recip(self) -> Self {
        1.0_f32 / self
    }

    #[inline]
    fn exp(self) -> Self {
        math::exp_f32(self)
    }

    #[inline]
    fn exp_m1(self) -> Self {
        math::expm1_f32(self)
    }

    #[inline]
    fn ln(self) -> Self {
        math::ln_f32(self)
    }

    #[inline]
    fn ln_1p(self) -> Self {
        math::ln_1p_f32(self)
    }

    #[inline]
    fn tanh(self) -> Self {
        math::tanh_f32(self)
    }

    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        math::sin_cos_f32(self)
    }

    #[inline]
    fn limexp(self, x_max: f64) -> Self {
        math::limexp_f32(self, x_max as f32)
    }

    #[inline]
    fn limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
        limexp_with_deriv_f32(self, x_max)
    }

    #[inline]
    fn softplus(self) -> Self {
        math::softplus_f32(self)
    }

    #[inline]
    fn sigmoid(self) -> Self {
        softplus_sigmoid_f32(self).1
    }

    #[inline]
    fn softplus_sigmoid(self) -> (Self, Self) {
        softplus_sigmoid_f32(self)
    }

    #[inline]
    fn smooth_abs(self, eps: f64) -> Self {
        smooth_abs_f32(self, eps)
    }
}

#[inline]
fn dd_is_nan(x: DoubleDouble) -> bool {
    x.rounded().is_nan() || x.lo().is_nan()
}

#[inline]
fn tanh_dd(x: DoubleDouble) -> DoubleDouble {
    if dd_is_nan(x) {
        return DoubleDouble::from(f64::NAN);
    }

    if x.is_zero() {
        return x;
    }

    let neg = x < DoubleDouble::ZERO;
    let ax = x.abs();

    if ax.rounded() >= 40.0 {
        return if neg {
            -DoubleDouble::ONE
        } else {
            DoubleDouble::ONE
        };
    }

    let e = ax.shifted(1).exp_m1();
    let mag = e / (e + DoubleDouble::from(2.0));

    if neg { -mag } else { mag }
}

impl BranchlessReal for DoubleDouble {
    type Mask = bool;

    #[inline(always)]
    fn constant_like(self, x: f64) -> Self {
        DoubleDouble::from(x)
    }

    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        self * a + b
    }

    #[inline(always)]
    fn lt(self, rhs: Self) -> bool {
        self < rhs
    }

    #[inline(always)]
    fn le(self, rhs: Self) -> bool {
        self <= rhs
    }

    #[inline(always)]
    fn gt(self, rhs: Self) -> bool {
        self > rhs
    }

    #[inline(always)]
    fn ge(self, rhs: Self) -> bool {
        self >= rhs
    }

    #[inline(always)]
    fn select(mask: bool, if_true: Self, if_false: Self) -> Self {
        if mask { if_true } else { if_false }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        DoubleDouble::abs(self)
    }

    #[inline]
    fn min(self, rhs: Self) -> Self {
        if dd_is_nan(self) {
            if dd_is_nan(rhs) {
                DoubleDouble::from(f64::NAN)
            } else {
                rhs
            }
        } else if dd_is_nan(rhs) {
            self
        } else if self.is_zero() && rhs.is_zero() {
            DoubleDouble::from(f64::from_bits(
                self.rounded().to_bits() | rhs.rounded().to_bits(),
            ))
        } else if self <= rhs {
            self
        } else {
            rhs
        }
    }

    #[inline]
    fn max(self, rhs: Self) -> Self {
        if dd_is_nan(self) {
            if dd_is_nan(rhs) {
                DoubleDouble::from(f64::NAN)
            } else {
                rhs
            }
        } else if dd_is_nan(rhs) {
            self
        } else if self.is_zero() && rhs.is_zero() {
            DoubleDouble::from(f64::from_bits(
                self.rounded().to_bits() & rhs.rounded().to_bits(),
            ))
        } else if self >= rhs {
            self
        } else {
            rhs
        }
    }

    #[inline]
    fn sqrt(self) -> Self {
        DoubleDouble::sqrt(self)
    }

    #[inline]
    fn recip(self) -> Self {
        DoubleDouble::ONE / self
    }

    #[inline]
    fn exp(self) -> Self {
        DoubleDouble::exp(self)
    }

    #[inline]
    fn exp_m1(self) -> Self {
        DoubleDouble::exp_m1(self)
    }

    #[inline]
    fn ln(self) -> Self {
        DoubleDouble::ln(self)
    }

    #[inline]
    fn ln_1p(self) -> Self {
        DoubleDouble::ln_1p(self)
    }

    #[inline]
    fn tanh(self) -> Self {
        tanh_dd(self)
    }

    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        DoubleDouble::sin_cos(self)
    }

    #[inline]
    fn limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
        if dd_is_nan(self) || x_max.is_nan() {
            let nan = DoubleDouble::from(f64::NAN);
            return (nan, nan);
        }

        let xmax = DoubleDouble::from(x_max);

        if self <= xmax {
            let e = self.exp();
            return (e, e);
        }

        let em = xmax.exp();

        if self.rounded().is_infinite() {
            return (
                DoubleDouble::from(f64::INFINITY),
                em * DoubleDouble::from(1.5),
            );
        }

        let d = self - xmax;
        let p = DoubleDouble::ONE + d;
        let inv_p = DoubleDouble::ONE / p;
        let frac = d / p;
        let poly_val = p + d.halved() * frac;
        let poly_der = DoubleDouble::from(1.5) - (inv_p * inv_p).halved();

        (em * poly_val, em * poly_der)
    }

    #[inline]
    fn softplus_sigmoid(self) -> (Self, Self) {
        if dd_is_nan(self) {
            let nan = DoubleDouble::from(f64::NAN);
            return (nan, nan);
        }

        let ax = self.abs();

        if ax.rounded() > 708.0 {
            return if self >= DoubleDouble::ZERO {
                (self, DoubleDouble::ONE)
            } else {
                let e = self.exp();
                (e, e)
            };
        }

        let e = (-ax).exp();
        let ln_term = e.ln_1p();
        let pos = self >= DoubleDouble::ZERO;
        let sp = (if pos { self } else { DoubleDouble::ZERO }) + ln_term;
        let sig = (if pos { DoubleDouble::ONE } else { e }) / (DoubleDouble::ONE + e);

        (sp, sig)
    }

    #[inline]
    fn smooth_abs(self, eps: f64) -> Self {
        self.hypot(DoubleDouble::from(eps))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval_branchless<T: BranchlessReal>(x: T, y: T) -> T {
        let eps = 1.0e-3;
        let c = x.smooth_clamp(x.constant_like(-2.0), x.constant_like(2.0), eps);
        let (sp, sig) = c.softplus_sigmoid();
        let (le, _led) = (c * x.constant_like(4.0)).limexp_with_deriv(3.0);
        let (s, co) = (y * x.constant_like(0.5)).sin_cos();

        sp * sig + le * x.constant_like(1.0e-2) + s.smooth_max(co, eps) + (x - y).smooth_abs(eps)
    }

    #[test]
    fn scalar_and_double_double_branchless_agree() {
        let x = 0.75_f64;
        let y = -0.35_f64;

        let v64 = eval_branchless(x, y);
        let v32 = eval_branchless(x as f32, y as f32);
        let vdd = eval_branchless(DoubleDouble::from(x), DoubleDouble::from(y));

        assert!((v64 - vdd.rounded()).abs() < 1.0e-14);
        assert!((f64::from(v32) - v64).abs() < 1.0e-5);
    }

    #[test]
    fn edge_cases_for_compact_model_ops() {
        let (v_inf, d_inf) = f64::INFINITY.limexp_with_deriv(10.0);
        assert_eq!(v_inf, f64::INFINITY);
        assert!((d_inf - 1.5 * math::exp_f64(10.0)).abs() < 1.0e-10);

        let (v_ninf, d_ninf) = f64::NEG_INFINITY.limexp_with_deriv(10.0);
        assert_eq!(v_ninf, 0.0);
        assert_eq!(d_ninf, 0.0);

        let (v_nan, d_nan) = f64::NAN.limexp_with_deriv(10.0);
        assert!(v_nan.is_nan() && d_nan.is_nan());

        assert_eq!(f64::INFINITY.softplus_sigmoid(), (f64::INFINITY, 1.0));
        assert_eq!(f64::NEG_INFINITY.softplus_sigmoid(), (0.0, 0.0));
        assert_eq!((-0.0_f64).min(0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!((-0.0_f64).max(0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(f64::NAN.min(3.0), 3.0);
        assert_eq!(3.0_f64.max(f64::NAN), 3.0);
        assert_eq!(f64::INFINITY.smooth_abs(1.0e-3), f64::INFINITY);
        assert!(f64::NAN.smooth_abs(1.0e-3).is_nan());
    }
}

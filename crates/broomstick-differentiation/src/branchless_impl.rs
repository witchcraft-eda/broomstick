//! Tier-1 [`BranchlessReal`] implementations for forward-mode [`Dual<V, V>`]
//! (including SIMD-vectorized `Dual<F64x4>`) and reverse-mode [`RevVar<'t, 'a, F>`].

use broomstick_core::{BranchlessMask, BranchlessReal, Float};

use crate::{Dual, RevVar};

#[inline]
fn smooth_extrema_weights<V: BranchlessReal>(a: V, b: V, eps: f64) -> (V, V) {
    let d = a - b;
    let r = d.smooth_abs(eps);
    let zero = a.zero_like();
    let one = a.one_like();
    let half = a.constant_like(0.5);
    let ae = a.constant_like(eps.abs());
    let denom = r + d.abs();
    let degenerate = r.le(zero) | denom.le(zero);
    let safe_r = V::select(degenerate, one, r);
    let safe_denom = V::select(degenerate, one, denom);
    let small_w = V::select(degenerate, zero, (half * (ae / safe_r)) * (ae / safe_denom));
    let big_w = one - small_w;
    let a_wins = a.ge(b);

    (
        V::select(a_wins, big_w, small_w),
        V::select(a_wins, small_w, big_w),
    )
}

impl<V: BranchlessReal> BranchlessReal for Dual<V, V> {
    type Mask = V::Mask;

    #[inline(always)]
    fn constant_like(self, x: f64) -> Self {
        Self::new(self.value.constant_like(x), self.value.zero_like())
    }

    #[inline(always)]
    fn zero_like(self) -> Self {
        let z = self.value.zero_like();
        Self::new(z, z)
    }

    #[inline(always)]
    fn one_like(self) -> Self {
        Self::new(self.value.one_like(), self.value.zero_like())
    }

    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        let value = self.value.mul_add(a.value, b.value);
        let tangent = self
            .tangent
            .mul_add(a.value, self.value.mul_add(a.tangent, b.tangent));

        Self::new(value, tangent)
    }

    #[inline(always)]
    fn lt(self, rhs: Self) -> Self::Mask {
        self.value.lt(rhs.value)
    }

    #[inline(always)]
    fn le(self, rhs: Self) -> Self::Mask {
        self.value.le(rhs.value)
    }

    #[inline(always)]
    fn gt(self, rhs: Self) -> Self::Mask {
        self.value.gt(rhs.value)
    }

    #[inline(always)]
    fn ge(self, rhs: Self) -> Self::Mask {
        self.value.ge(rhs.value)
    }

    #[inline(always)]
    fn select(mask: Self::Mask, if_true: Self, if_false: Self) -> Self {
        Self::new(
            V::select(mask, if_true.value, if_false.value),
            V::select(mask, if_true.tangent, if_false.tangent),
        )
    }

    #[inline(always)]
    fn abs(self) -> Self {
        let zero = self.value.zero_like();
        let neg = self.value.lt(zero);
        let pos = self.value.gt(zero);
        let tangent = V::select(
            neg,
            -self.tangent,
            V::select(pos, self.tangent, self.value * zero),
        );

        Self::new(self.value.abs(), tangent)
    }

    #[inline(always)]
    fn min(self, rhs: Self) -> Self {
        let rhs_is_nan = !rhs.value.le(rhs.value);
        let pick_self = self.value.lt(rhs.value) | rhs_is_nan;

        Self::new(
            self.value.min(rhs.value),
            V::select(pick_self, self.tangent, rhs.tangent),
        )
    }

    #[inline(always)]
    fn max(self, rhs: Self) -> Self {
        let rhs_is_nan = !rhs.value.le(rhs.value);
        let pick_self = self.value.gt(rhs.value) | rhs_is_nan;

        Self::new(
            self.value.max(rhs.value),
            V::select(pick_self, self.tangent, rhs.tangent),
        )
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        let r = self.value.sqrt();

        Self::new(r, self.tangent / (r + r))
    }

    #[inline(always)]
    fn recip(self) -> Self {
        let inv = self.value.recip();

        Self::new(inv, -(self.tangent * inv) * inv)
    }

    #[inline]
    fn exp(self) -> Self {
        let e = self.value.exp();

        Self::new(e, e * self.tangent)
    }

    #[inline]
    fn exp_m1(self) -> Self {
        let em1 = self.value.exp_m1();
        let one = self.value.one_like();

        Self::new(em1, (em1 + one) * self.tangent)
    }

    #[inline]
    fn ln(self) -> Self {
        Self::new(self.value.ln(), self.tangent / self.value)
    }

    #[inline]
    fn ln_1p(self) -> Self {
        let one = self.value.one_like();

        Self::new(self.value.ln_1p(), self.tangent / (one + self.value))
    }

    #[inline]
    fn tanh(self) -> Self {
        let t = self.value.tanh();
        let one = self.value.one_like();
        let sech2 = (-t).mul_add(t, one);

        Self::new(t, sech2 * self.tangent)
    }

    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        let (s, c) = self.value.sin_cos();

        (
            Self::new(s, c * self.tangent),
            Self::new(c, -s * self.tangent),
        )
    }

    #[inline]
    fn limexp(self, x_max: f64) -> Self {
        let (val, der) = self.value.limexp_with_deriv(x_max);

        Self::new(val, der * self.tangent)
    }

    #[inline]
    fn limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
        let xmax = self.value.constant_like(x_max);
        let in_exp = self.value.le(xmax);
        let (val, der) = self.value.limexp_with_deriv(x_max);

        if in_exp.all() {
            return (
                Self::new(val, der * self.tangent),
                Self::new(der, val * self.tangent),
            );
        }

        let zero = self.value.zero_like();
        let one = self.value.one_like();
        let d = V::select(in_exp, zero, self.value - xmax);
        let inv_p = (one + d).recip();
        let em = xmax.exp();
        let d2 = V::select(in_exp, val, em * (inv_p * inv_p * inv_p));

        (
            Self::new(val, der * self.tangent),
            Self::new(der, d2 * self.tangent),
        )
    }

    #[inline]
    fn softplus(self) -> Self {
        let (sp, sig) = self.value.softplus_sigmoid();

        Self::new(sp, sig * self.tangent)
    }

    #[inline]
    fn sigmoid(self) -> Self {
        let sig = self.value.sigmoid();
        let one = self.value.one_like();

        Self::new(sig, (sig * (one - sig)) * self.tangent)
    }

    #[inline]
    fn softplus_sigmoid(self) -> (Self, Self) {
        let (sp, sig) = self.value.softplus_sigmoid();
        let one = self.value.one_like();

        (
            Self::new(sp, sig * self.tangent),
            Self::new(sig, (sig * (one - sig)) * self.tangent),
        )
    }

    #[inline]
    fn smooth_abs(self, eps: f64) -> Self {
        let r = self.value.smooth_abs(eps);
        let zero = self.value.zero_like();
        let one = self.value.one_like();
        let is_zero = r.le(zero);
        let safe_r = V::select(is_zero, one, r);
        let deriv = V::select(is_zero, zero, self.value / safe_r);

        Self::new(r, deriv * self.tangent)
    }

    #[inline]
    fn smooth_max(self, rhs: Self, eps: f64) -> Self {
        let val = self.value.smooth_max(rhs.value, eps);
        let (w_a, w_b) = smooth_extrema_weights(self.value, rhs.value, eps);
        let tangent = w_a.mul_add(self.tangent, w_b * rhs.tangent);

        Self::new(val, tangent)
    }

    #[inline]
    fn smooth_min(self, rhs: Self, eps: f64) -> Self {
        let val = self.value.smooth_min(rhs.value, eps);
        let (w_max_a, w_max_b) = smooth_extrema_weights(self.value, rhs.value, eps);
        let tangent = w_max_b.mul_add(self.tangent, w_max_a * rhs.tangent);

        Self::new(val, tangent)
    }
}

impl<'t, 'a, F> BranchlessReal for RevVar<'t, 'a, F>
where
    F: Float + BranchlessReal<Mask = bool>,
{
    type Mask = bool;

    #[inline(always)]
    fn constant_like(self, x: f64) -> Self {
        self.tape_constant(F::from_f64(x))
    }

    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        let val = BranchlessReal::mul_add(self.value(), a.value(), b.value());
        let prod = self.push_binary_op(a, a.value(), self.value(), self.value() * a.value());

        prod.push_binary_op(b, F::ONE, F::ONE, val)
    }

    #[inline(always)]
    fn lt(self, rhs: Self) -> bool {
        BranchlessReal::lt(self.value(), rhs.value())
    }

    #[inline(always)]
    fn le(self, rhs: Self) -> bool {
        BranchlessReal::le(self.value(), rhs.value())
    }

    #[inline(always)]
    fn gt(self, rhs: Self) -> bool {
        BranchlessReal::gt(self.value(), rhs.value())
    }

    #[inline(always)]
    fn ge(self, rhs: Self) -> bool {
        BranchlessReal::ge(self.value(), rhs.value())
    }

    #[inline(always)]
    fn select(mask: bool, if_true: Self, if_false: Self) -> Self {
        if mask { if_true } else { if_false }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        RevVar::abs(self)
    }

    #[inline(always)]
    fn min(self, rhs: Self) -> Self {
        let a = self.value();
        let b = rhs.value();

        if a.is_nan() {
            rhs
        } else if b.is_nan() {
            self
        } else if a == F::ZERO && b == F::ZERO {
            if a.is_sign_negative() { self } else { rhs }
        } else if a <= b {
            self
        } else {
            rhs
        }
    }

    #[inline(always)]
    fn max(self, rhs: Self) -> Self {
        let a = self.value();
        let b = rhs.value();

        if a.is_nan() {
            rhs
        } else if b.is_nan() {
            self
        } else if a == F::ZERO && b == F::ZERO {
            if a.is_sign_positive() { self } else { rhs }
        } else if a >= b {
            self
        } else {
            rhs
        }
    }

    #[inline]
    fn sqrt(self) -> Self {
        let s = BranchlessReal::sqrt(self.value());
        let d = F::ONE / (s + s);

        self.push_unary_op(d, s)
    }

    #[inline]
    fn recip(self) -> Self {
        RevVar::recip(self)
    }

    #[inline]
    fn exp(self) -> Self {
        let e = BranchlessReal::exp(self.value());

        self.push_unary_op(e, e)
    }

    #[inline]
    fn exp_m1(self) -> Self {
        let v = BranchlessReal::exp_m1(self.value());

        self.push_unary_op(v + F::ONE, v)
    }

    #[inline]
    fn ln(self) -> Self {
        let x = self.value();

        self.push_unary_op(F::ONE / x, BranchlessReal::ln(x))
    }

    #[inline]
    fn ln_1p(self) -> Self {
        let x = self.value();

        self.push_unary_op(F::ONE / (F::ONE + x), BranchlessReal::ln_1p(x))
    }

    #[inline]
    fn tanh(self) -> Self {
        let t = BranchlessReal::tanh(self.value());
        let sech2 = BranchlessReal::mul_add(-t, t, F::ONE);

        self.push_unary_op(sech2, t)
    }

    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        let (s, c) = BranchlessReal::sin_cos(self.value());

        self.push_unary_pair_op(c, s, -s, c)
    }

    #[inline]
    fn limexp(self, x_max: f64) -> Self {
        let (val, der) = BranchlessReal::limexp_with_deriv(self.value(), x_max);

        self.push_unary_op(der, val)
    }

    #[inline]
    fn limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
        let x = self.value();
        let (val, der) = BranchlessReal::limexp_with_deriv(x, x_max);
        let xm = F::from_f64(x_max);

        let d2 = if x <= xm {
            val
        } else {
            let d = x - xm;
            let inv_p = F::ONE / (F::ONE + d);
            let em = BranchlessReal::exp(xm);

            em * (inv_p * inv_p * inv_p)
        };

        self.push_unary_pair_op(der, val, d2, der)
    }

    #[inline]
    fn softplus(self) -> Self {
        let (sp, sig) = BranchlessReal::softplus_sigmoid(self.value());

        self.push_unary_op(sig, sp)
    }

    #[inline]
    fn sigmoid(self) -> Self {
        let sig = BranchlessReal::sigmoid(self.value());

        self.push_unary_op(sig * (F::ONE - sig), sig)
    }

    #[inline]
    fn softplus_sigmoid(self) -> (Self, Self) {
        let (sp, sig) = BranchlessReal::softplus_sigmoid(self.value());

        self.push_unary_pair_op(sig, sp, sig * (F::ONE - sig), sig)
    }

    #[inline]
    fn smooth_abs(self, eps: f64) -> Self {
        let x = self.value();
        let r = BranchlessReal::smooth_abs(x, eps);
        let d = if r <= F::ZERO { F::ZERO } else { x / r };

        self.push_unary_op(d, r)
    }

    #[inline]
    fn smooth_max(self, rhs: Self, eps: f64) -> Self {
        let a = self.value();
        let b = rhs.value();
        let val = BranchlessReal::smooth_max(a, b, eps);
        let (w_a, w_b) = smooth_extrema_weights(a, b, eps);

        self.push_binary_op(rhs, w_a, w_b, val)
    }

    #[inline]
    fn smooth_min(self, rhs: Self, eps: f64) -> Self {
        let a = self.value();
        let b = rhs.value();
        let val = BranchlessReal::smooth_min(a, b, eps);
        let (w_max_a, w_max_b) = smooth_extrema_weights(a, b, eps);

        self.push_binary_op(rhs, w_max_b, w_max_a, val)
    }
}

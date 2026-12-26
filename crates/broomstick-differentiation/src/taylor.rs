//! Arbitrary-order truncated univariate Taylor arithmetic `Taylor<F, N>`.
//!
//! Represents a truncated Taylor polynomial $f(x_0 + t) = \sum_{k=0}^{N-1} c_k t^k$
//! where $c_k = f^{(k)}(x_0) / k!$. All arithmetic and transcendental recurrences
//! execute in $O(N^2)$ scalar operations with zero heap allocations and
//! `#![forbid(unsafe_code)]`.

use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use broomstick_core::{Arithmetic, Conjugate, Elementary, Field, Float, Magnitude, One, Zero};

/// Truncated Taylor polynomial storing `N` normalized Taylor coefficients
/// `[c_0, c_1, ..., c_{N-1}]` ($c_k = f^{(k)}(x_0) / k!$), up to derivative order `N - 1`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct Taylor<F, const N: usize> {
    coeffs: [F; N],
}

impl<F: Float, const N: usize> Default for Taylor<F, N> {
    #[inline]
    fn default() -> Self {
        Self::constant(F::ZERO)
    }
}

impl<F: Float, const N: usize> Zero for Taylor<F, N> {
    const ZERO: Self = Self {
        coeffs: [F::ZERO; N],
    };

    #[inline]
    fn is_zero(&self) -> bool {
        self.coeffs.iter().all(|c| c.is_zero())
    }
}

impl<F: Float, const N: usize> One for Taylor<F, N> {
    const ONE: Self = {
        let mut c = [F::ZERO; N];
        if N > 0 {
            c[0] = F::ONE;
        }
        Self { coeffs: c }
    };

    #[inline]
    fn is_one(&self) -> bool {
        if N == 0 {
            return true;
        }

        self.coeffs[0].is_one() && self.coeffs[1..].iter().all(|c| c.is_zero())
    }
}

impl<F: Float, const N: usize> Taylor<F, N> {
    /// Construct from raw normalized Taylor coefficients `[c_0, ..., c_{N-1}]`.
    #[inline]
    pub const fn from_coeffs(coeffs: [F; N]) -> Self {
        Self { coeffs }
    }

    /// Lift a scalar constant `c_0` (all higher coefficients zero).
    #[inline]
    pub fn constant(value: F) -> Self {
        let mut coeffs = [F::ZERO; N];

        if N > 0 {
            coeffs[0] = value;
        }

        Self { coeffs }
    }

    /// Seed the independent variable `x0 + 1 * t` ($c_0 = x_0$, $c_1 = 1$).
    #[inline]
    pub fn variable(x0: F) -> Self {
        let mut coeffs = [F::ZERO; N];

        if N > 0 {
            coeffs[0] = x0;
        }

        if N > 1 {
            coeffs[1] = F::ONE;
        }

        Self { coeffs }
    }

    /// Borrow all normalized Taylor coefficients `[c_0, ..., c_{N-1}]`.
    #[inline]
    #[must_use]
    pub const fn coeffs(&self) -> &[F; N] {
        &self.coeffs
    }

    /// Return the primal value $c_0 = f(x_0)$ (or `0` when `N == 0`).
    #[inline]
    #[must_use]
    pub fn value(&self) -> F {
        if N > 0 { self.coeffs[0] } else { F::ZERO }
    }

    /// Return the `k`-th normalized Taylor coefficient $c_k = f^{(k)}(x_0) / k!$.
    #[inline]
    #[must_use]
    pub fn coeff(&self, k: usize) -> F {
        self.coeffs[k]
    }

    /// Return the `k`-th true derivative $f^{(k)}(x_0) = k! \cdot c_k$.
    #[inline]
    #[must_use]
    pub fn derivative(&self, k: usize) -> F {
        let mut fact = F::ONE;

        for j in 2..=k {
            fact *= F::from_f64(j as f64);
        }

        self.coeffs[k] * fact
    }

    /// Return all true derivatives `[f(x0), f'(x0), ..., f^{(N-1)}(x0)]`.
    #[inline]
    #[must_use]
    pub fn derivatives(&self) -> [F; N] {
        let mut out = [F::ZERO; N];
        let mut fact = F::ONE;

        for (k, slot) in out.iter_mut().enumerate() {
            if k >= 2 {
                fact *= F::from_f64(k as f64);
            }

            *slot = self.coeffs[k] * fact;
        }

        out
    }

    /// Evaluate the truncated Taylor polynomial $\sum_{k=0}^{N-1} c_k \Delta^k$ via Horner's method.
    #[inline]
    #[must_use]
    pub fn eval(&self, delta: F) -> F {
        let mut acc = F::ZERO;

        for &c in self.coeffs.iter().rev() {
            acc = acc.mul_add(delta, c);
        }

        acc
    }

    /// Multiplicative inverse `1 / self` in $O(N^2)$.
    #[inline]
    pub fn recip(self) -> Self {
        Self::ONE / self
    }

    /// Square `self * self` in $O(N^2)$.
    #[inline]
    pub fn square(self) -> Self {
        self * self
    }

    /// Square root `sqrt(self)` via $s_0 = \sqrt{a_0}$,
    /// $s_k = \frac{1}{2 s_0}(a_k - \sum_{j=1}^{k-1} s_j s_{k-j})$.
    pub fn sqrt(self) -> Self {
        let mut s = [F::ZERO; N];

        if N == 0 {
            return Self { coeffs: s };
        }

        s[0] = self.coeffs[0].sqrt();
        let inv_2s0 = F::ONE / ((F::ONE + F::ONE) * s[0]);

        for k in 1..N {
            let mut sum = F::ZERO;

            for j in 1..k {
                sum += s[j] * s[k - j];
            }

            s[k] = (self.coeffs[k] - sum) * inv_2s0;
        }

        Self { coeffs: s }
    }

    /// Natural exponential `exp(self)` via $e_0 = e^{a_0}$,
    /// $e_k = \frac{1}{k} \sum_{j=1}^{k} j a_j e_{k-j}$.
    pub fn exp(self) -> Self {
        let mut e = [F::ZERO; N];

        if N == 0 {
            return Self { coeffs: e };
        }

        e[0] = self.coeffs[0].exp();

        for k in 1..N {
            let mut sum = F::ZERO;

            for j in 1..=k {
                sum += F::from_f64(j as f64) * self.coeffs[j] * e[k - j];
            }

            e[k] = sum / F::from_f64(k as f64);
        }

        Self { coeffs: e }
    }

    /// `exp(self) - 1` preserving precision when `self.value()` is near zero.
    pub fn exp_m1(self) -> Self {
        let mut out = self.exp();

        if N > 0 {
            out.coeffs[0] = self.coeffs[0].exp_m1();
        }

        out
    }

    /// Natural logarithm `ln(self)` via $\ell_0 = \ln(a_0)$,
    /// $\ell_k = \frac{1}{a_0}(a_k - \frac{1}{k} \sum_{j=1}^{k-1} j \ell_j a_{k-j})$.
    pub fn ln(self) -> Self {
        let mut l = [F::ZERO; N];

        if N == 0 {
            return Self { coeffs: l };
        }

        let inv_a0 = F::ONE / self.coeffs[0];
        l[0] = self.coeffs[0].ln();

        for k in 1..N {
            let mut sum = F::ZERO;

            for j in 1..k {
                sum += F::from_f64(j as f64) * l[j] * self.coeffs[k - j];
            }

            l[k] = (self.coeffs[k] - sum / F::from_f64(k as f64)) * inv_a0;
        }

        Self { coeffs: l }
    }

    /// `ln(1 + self)` preserving precision when `self.value()` is near zero.
    pub fn ln_1p(self) -> Self {
        let mut shifted = self;

        if N > 0 {
            shifted.coeffs[0] = F::ONE + self.coeffs[0];
        }

        let mut out = shifted.ln();

        if N > 0 {
            out.coeffs[0] = self.coeffs[0].ln_1p();
        }

        out
    }

    /// Simultaneous `(sin(self), cos(self))` via coupled ODE recurrences:
    /// $s_k = \frac{1}{k}\sum_{j=1}^k j a_j c_{k-j}$,
    /// $c_k = -\frac{1}{k}\sum_{j=1}^k j a_j s_{k-j}$.
    pub fn sin_cos(self) -> (Self, Self) {
        let mut s = [F::ZERO; N];
        let mut c = [F::ZERO; N];

        if N == 0 {
            return (Self { coeffs: s }, Self { coeffs: c });
        }

        let (s0, c0) = self.coeffs[0].sin_cos();
        s[0] = s0;
        c[0] = c0;

        for k in 1..N {
            let mut sum_s = F::ZERO;
            let mut sum_c = F::ZERO;

            for j in 1..=k {
                let ja = F::from_f64(j as f64) * self.coeffs[j];
                sum_s += ja * c[k - j];
                sum_c += ja * s[k - j];
            }

            let inv_k = F::ONE / F::from_f64(k as f64);
            s[k] = sum_s * inv_k;
            c[k] = -sum_c * inv_k;
        }

        (Self { coeffs: s }, Self { coeffs: c })
    }

    /// Sine `sin(self)`.
    #[inline]
    pub fn sin(self) -> Self {
        self.sin_cos().0
    }

    /// Cosine `cos(self)`.
    #[inline]
    pub fn cos(self) -> Self {
        self.sin_cos().1
    }

    /// Tangent `tan(self)`.
    #[inline]
    pub fn tan(self) -> Self {
        let (s, c) = self.sin_cos();
        s / c
    }

    /// Simultaneous `(sinh(self), cosh(self))` via coupled hyperbolic ODE recurrences.
    pub fn sinh_cosh(self) -> (Self, Self) {
        let mut sh = [F::ZERO; N];
        let mut ch = [F::ZERO; N];

        if N == 0 {
            return (Self { coeffs: sh }, Self { coeffs: ch });
        }

        sh[0] = self.coeffs[0].sinh();
        ch[0] = self.coeffs[0].cosh();

        for k in 1..N {
            let mut sum_s = F::ZERO;
            let mut sum_c = F::ZERO;

            for j in 1..=k {
                let ja = F::from_f64(j as f64) * self.coeffs[j];
                sum_s += ja * ch[k - j];
                sum_c += ja * sh[k - j];
            }

            let inv_k = F::ONE / F::from_f64(k as f64);
            sh[k] = sum_s * inv_k;
            ch[k] = sum_c * inv_k;
        }

        (Self { coeffs: sh }, Self { coeffs: ch })
    }

    /// Hyperbolic sine `sinh(self)`.
    #[inline]
    pub fn sinh(self) -> Self {
        self.sinh_cosh().0
    }

    /// Hyperbolic cosine `cosh(self)`.
    #[inline]
    pub fn cosh(self) -> Self {
        self.sinh_cosh().1
    }

    /// Hyperbolic tangent `tanh(self)`.
    #[inline]
    pub fn tanh(self) -> Self {
        let (s, c) = self.sinh_cosh();
        s / c
    }

    /// Helper: solve `y' = u' / w` with initial value `y0`.
    fn integrate_quotient(u: Self, w: Self, y0: F) -> Self {
        let mut y = [F::ZERO; N];

        if N == 0 {
            return Self { coeffs: y };
        }

        y[0] = y0;
        let inv_w0 = F::ONE / w.coeffs[0];

        for k in 1..N {
            let mut sum = F::ZERO;

            for j in 1..k {
                sum += F::from_f64(j as f64) * y[j] * w.coeffs[k - j];
            }

            let kf = F::from_f64(k as f64);
            y[k] = (kf * u.coeffs[k] - sum) * inv_w0 / kf;
        }

        Self { coeffs: y }
    }

    /// Inverse tangent `atan(self)` via $y' = a' / (1 + a^2)$.
    pub fn atan(self) -> Self {
        let w = Self::ONE + self.square();
        Self::integrate_quotient(self, w, self.value().atan())
    }

    /// Inverse sine `asin(self)` via $y' = a' / \sqrt{1 - a^2}$.
    pub fn asin(self) -> Self {
        let w = (Self::ONE - self.square()).sqrt();
        Self::integrate_quotient(self, w, self.value().asin())
    }

    /// Inverse cosine `acos(self)` via $y' = -a' / \sqrt{1 - a^2}$.
    pub fn acos(self) -> Self {
        let w = (Self::ONE - self.square()).sqrt();
        Self::integrate_quotient(-self, w, self.value().acos())
    }

    /// Inverse hyperbolic sine `asinh(self)` via $y' = a' / \sqrt{1 + a^2}$.
    pub fn asinh(self) -> Self {
        let w = (Self::ONE + self.square()).sqrt();
        Self::integrate_quotient(self, w, self.value().asinh())
    }

    /// Inverse hyperbolic tangent `atanh(self)` via $y' = a' / (1 - a^2)$.
    pub fn atanh(self) -> Self {
        let w = Self::ONE - self.square();
        Self::integrate_quotient(self, w, self.value().atanh())
    }

    /// Inverse hyperbolic cosine `acosh(self)` via $y' = a' / \sqrt{a^2 - 1}$.
    pub fn acosh(self) -> Self {
        let w = (self.square() - Self::ONE).sqrt();
        Self::integrate_quotient(self, w, self.value().acosh())
    }

    /// Base-two exponential `2^self = exp(self * ln 2)`.
    #[inline]
    pub fn exp2(self) -> Self {
        (self * F::from_f64(core::f64::consts::LN_2)).exp()
    }

    /// Logarithm in base `base`: `ln(self) / ln(base)`.
    #[inline]
    pub fn log(self, base: F) -> Self {
        self.ln() / base.ln()
    }

    /// Base-two logarithm `log2(self)`.
    #[inline]
    pub fn log2(self) -> Self {
        self.ln() * F::from_f64(core::f64::consts::LOG2_E)
    }

    /// Base-ten logarithm `log10(self)`.
    #[inline]
    pub fn log10(self) -> Self {
        self.ln() * F::from_f64(core::f64::consts::LOG10_E)
    }

    /// Real cube root `cbrt(self)`.
    #[inline]
    pub fn cbrt(self) -> Self {
        if N == 0 {
            return Self::ZERO;
        }

        let a0 = self.coeffs[0];

        if a0 < F::ZERO {
            -(-self).powf(F::ONE / F::from_f64(3.0))
        } else {
            self.powf(F::ONE / F::from_f64(3.0))
        }
    }

    /// Fused multiply-add `self * a + b`.
    #[inline]
    pub fn mul_add(self, a: Self, b: Self) -> Self {
        self * a + b
    }

    /// Integer power `self^exp` via binary exponentiation.
    pub fn powi(self, exp: i32) -> Self {
        if exp == 0 {
            return Self::ONE;
        }

        let mut base = if exp < 0 { self.recip() } else { self };
        let mut n = exp.unsigned_abs();
        let mut acc = Self::ONE;

        while n > 0 {
            if (n & 1) != 0 {
                acc *= base;
            }

            n >>= 1;

            if n > 0 {
                base *= base;
            }
        }

        acc
    }

    /// Real power `self^p` via the exact ODE recurrence
    /// $y_k = \frac{1}{k a_0} \sum_{j=1}^k (p j - (k - j)) a_j y_{k-j}$ for $a_0 \neq 0$.
    pub fn powf(self, p: F) -> Self {
        if p == F::ZERO {
            return Self::ONE;
        }

        if p == F::ONE {
            return self;
        }

        let mut y = [F::ZERO; N];

        if N == 0 {
            return Self { coeffs: y };
        }

        let a0 = self.coeffs[0];
        y[0] = a0.powf(p);
        let inv_a0 = F::ONE / a0;

        for k in 1..N {
            let mut sum = F::ZERO;
            let kf = F::from_f64(k as f64);

            for j in 1..=k {
                let jf = F::from_f64(j as f64);
                let factor = p * jf - (kf - jf);
                sum += factor * self.coeffs[j] * y[k - j];
            }

            y[k] = (sum * inv_a0) / kf;
        }

        Self { coeffs: y }
    }
}

/// Evaluate exact univariate derivatives `[f(x0), f'(x0), ..., f^{(N-1)}(x0)]`
/// up to order `N - 1` using truncated Taylor arithmetic.
#[inline]
pub fn taylor_derivatives<F: Float, const N: usize>(
    f: impl FnOnce(Taylor<F, N>) -> Taylor<F, N>,
    x0: F,
) -> [F; N] {
    f(Taylor::variable(x0)).derivatives()
}

impl<F: Float, const N: usize> Neg for Taylor<F, N> {
    type Output = Self;

    #[inline]
    fn neg(mut self) -> Self {
        for c in &mut self.coeffs {
            *c = -*c;
        }

        self
    }
}

impl<F: Float, const N: usize> Add for Taylor<F, N> {
    type Output = Self;

    #[inline]
    fn add(mut self, rhs: Self) -> Self {
        self += rhs;
        self
    }
}

impl<F: Float, const N: usize> AddAssign for Taylor<F, N> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        for (a, &b) in self.coeffs.iter_mut().zip(&rhs.coeffs) {
            *a += b;
        }
    }
}

impl<F: Float, const N: usize> Sub for Taylor<F, N> {
    type Output = Self;

    #[inline]
    fn sub(mut self, rhs: Self) -> Self {
        self -= rhs;
        self
    }
}

impl<F: Float, const N: usize> SubAssign for Taylor<F, N> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        for (a, &b) in self.coeffs.iter_mut().zip(&rhs.coeffs) {
            *a -= b;
        }
    }
}

impl<F: Float, const N: usize> Mul for Taylor<F, N> {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        let mut out = [F::ZERO; N];

        for k in 0..N {
            let mut sum = F::ZERO;

            for j in 0..=k {
                sum += self.coeffs[j] * rhs.coeffs[k - j];
            }

            out[k] = sum;
        }

        Self { coeffs: out }
    }
}

impl<F: Float, const N: usize> MulAssign for Taylor<F, N> {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl<F: Float, const N: usize> Div for Taylor<F, N> {
    type Output = Self;

    fn div(self, rhs: Self) -> Self {
        let mut out = [F::ZERO; N];

        if N == 0 {
            return Self { coeffs: out };
        }

        let inv_b0 = F::ONE / rhs.coeffs[0];
        out[0] = self.coeffs[0] * inv_b0;

        for k in 1..N {
            let mut sum = F::ZERO;

            for j in 1..=k {
                sum += rhs.coeffs[j] * out[k - j];
            }

            out[k] = (self.coeffs[k] - sum) * inv_b0;
        }

        Self { coeffs: out }
    }
}

impl<F: Float, const N: usize> DivAssign for Taylor<F, N> {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl<F: Float, const N: usize> Add<F> for Taylor<F, N> {
    type Output = Self;

    #[inline]
    fn add(mut self, rhs: F) -> Self {
        if N > 0 {
            self.coeffs[0] += rhs;
        }

        self
    }
}

impl<F: Float, const N: usize> Sub<F> for Taylor<F, N> {
    type Output = Self;

    #[inline]
    fn sub(mut self, rhs: F) -> Self {
        if N > 0 {
            self.coeffs[0] -= rhs;
        }

        self
    }
}

impl<F: Float, const N: usize> Mul<F> for Taylor<F, N> {
    type Output = Self;

    #[inline]
    fn mul(mut self, rhs: F) -> Self {
        for c in &mut self.coeffs {
            *c *= rhs;
        }

        self
    }
}

impl<F: Float, const N: usize> Div<F> for Taylor<F, N> {
    type Output = Self;

    #[inline]
    fn div(mut self, rhs: F) -> Self {
        let inv = F::ONE / rhs;

        for c in &mut self.coeffs {
            *c *= inv;
        }

        self
    }
}

impl<F: Float, const N: usize> Field for Taylor<F, N> {}

impl<F: Copy, const N: usize> Conjugate for Taylor<F, N> {
    #[inline]
    fn conj(self) -> Self {
        self
    }
}

impl<F: Float, const N: usize> Magnitude for Taylor<F, N> {
    type Real = F;

    #[inline]
    fn abs(self) -> F {
        Magnitude::abs(self.value())
    }

    #[inline]
    fn abs_sq(self) -> F {
        let v = self.value();
        v * v
    }
}

impl<F: Float, const N: usize> Arithmetic for Taylor<F, N> {
    #[inline]
    fn is_finite(self) -> bool {
        self.coeffs.iter().all(|c| c.is_finite())
    }

    #[inline]
    fn from_real(re: F) -> Self {
        Self::constant(re)
    }

    #[inline]
    fn real(self) -> F {
        self.value()
    }

    #[inline]
    fn imag(self) -> F {
        F::ZERO
    }

    #[inline]
    fn scale(self, s: F) -> Self {
        self * s
    }

    #[inline]
    fn scale_ratio(self, factor: F, divisor: F) -> Self {
        Self {
            coeffs: core::array::from_fn(|i| self.coeffs[i].scale_ratio(factor, divisor)),
        }
    }

    #[inline]
    fn mul_add(self, a: Self, b: Self) -> Self {
        Self::mul_add(self, a, b)
    }
}

impl<F: Float, const N: usize> Elementary for Taylor<F, N> {
    #[inline]
    fn sin(self) -> Self {
        Self::sin(self)
    }

    #[inline]
    fn cos(self) -> Self {
        Self::cos(self)
    }

    #[inline]
    fn tan(self) -> Self {
        Self::tan(self)
    }

    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        Self::sin_cos(self)
    }

    #[inline]
    fn asin(self) -> Self {
        Self::asin(self)
    }

    #[inline]
    fn acos(self) -> Self {
        Self::acos(self)
    }

    #[inline]
    fn atan(self) -> Self {
        Self::atan(self)
    }

    #[inline]
    fn sinh(self) -> Self {
        Self::sinh(self)
    }

    #[inline]
    fn cosh(self) -> Self {
        Self::cosh(self)
    }

    #[inline]
    fn sinh_cosh(self) -> (Self, Self) {
        Self::sinh_cosh(self)
    }

    #[inline]
    fn tanh(self) -> Self {
        Self::tanh(self)
    }

    #[inline]
    fn asinh(self) -> Self {
        Self::asinh(self)
    }

    #[inline]
    fn acosh(self) -> Self {
        Self::acosh(self)
    }

    #[inline]
    fn atanh(self) -> Self {
        Self::atanh(self)
    }

    #[inline]
    fn recip(self) -> Self {
        Self::recip(self)
    }

    #[inline]
    fn powi(self, exponent: i32) -> Self {
        Self::powi(self, exponent)
    }

    #[inline]
    fn powf(self, exponent: Self::Real) -> Self {
        Self::powf(self, exponent)
    }

    #[inline]
    fn exp(self) -> Self {
        Self::exp(self)
    }

    #[inline]
    fn exp2(self) -> Self {
        Self::exp2(self)
    }

    #[inline]
    fn exp_m1(self) -> Self {
        Self::exp_m1(self)
    }

    #[inline]
    fn ln(self) -> Self {
        Self::ln(self)
    }

    #[inline]
    fn ln_1p(self) -> Self {
        Self::ln_1p(self)
    }

    #[inline]
    fn log(self, base: Self::Real) -> Self {
        Self::log(self, base)
    }

    #[inline]
    fn log2(self) -> Self {
        Self::log2(self)
    }

    #[inline]
    fn log10(self) -> Self {
        Self::log10(self)
    }

    #[inline]
    fn sqrt(self) -> Self {
        Self::sqrt(self)
    }

    #[inline]
    fn cbrt(self) -> Self {
        Self::cbrt(self)
    }
}

macro_rules! impl_left_scalar_taylor {
    ($f:ty) => {
        impl<const N: usize> Add<Taylor<$f, N>> for $f {
            type Output = Taylor<$f, N>;

            #[inline]
            fn add(self, mut rhs: Taylor<$f, N>) -> Self::Output {
                if N > 0 {
                    rhs.coeffs[0] += self;
                }

                rhs
            }
        }

        impl<const N: usize> Sub<Taylor<$f, N>> for $f {
            type Output = Taylor<$f, N>;

            #[inline]
            fn sub(self, mut rhs: Taylor<$f, N>) -> Self::Output {
                for c in &mut rhs.coeffs {
                    *c = -*c;
                }

                if N > 0 {
                    rhs.coeffs[0] += self;
                }

                rhs
            }
        }

        impl<const N: usize> Mul<Taylor<$f, N>> for $f {
            type Output = Taylor<$f, N>;

            #[inline]
            fn mul(self, mut rhs: Taylor<$f, N>) -> Self::Output {
                for c in &mut rhs.coeffs {
                    *c *= self;
                }

                rhs
            }
        }

        impl<const N: usize> Div<Taylor<$f, N>> for $f {
            type Output = Taylor<$f, N>;

            #[inline]
            fn div(self, rhs: Taylor<$f, N>) -> Self::Output {
                Taylor::constant(self) / rhs
            }
        }
    };
}

impl_left_scalar_taylor!(f32);
impl_left_scalar_taylor!(f64);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn taylor_order_10_matches_exact_analytical_derivatives() {
        // 1. exp(2x): d^k/dx^k exp(2x) = 2^k exp(2x).
        let x0 = 0.35_f64;
        let d_exp = taylor_derivatives::<f64, 11>(|x| (2.0 * x).exp(), x0);
        let e2x = (2.0 * x0).exp();

        for (k, &dk) in d_exp.iter().enumerate() {
            let exact = 2.0_f64.powi(k as i32) * e2x;
            let rel = (dk - exact).abs() / exact.abs().max(1.0);
            assert!(
                rel < 1e-13,
                "exp order {k}: got {dk}, exact {exact}, rel={rel}"
            );
        }

        // 2. sin(x) and cos(x) up to order 10.
        let d_sin = taylor_derivatives::<f64, 11>(Taylor::sin, x0);
        let (s0, c0) = x0.sin_cos();
        let cycle = [s0, c0, -s0, -c0];

        for (k, &dk) in d_sin.iter().enumerate() {
            let exact = cycle[k % 4];
            assert!(
                (dk - exact).abs() < 1e-13,
                "sin order {k}: got {dk}, exact {exact}"
            );
        }

        // 3. 1 / (1 - x) at x0 = 0: d^k/dx^k = k! (c_k == 1.0 for all k!).
        let inv = (1.0 - Taylor::<f64, 11>::variable(0.0)).recip();

        for k in 0..11 {
            assert!((inv.coeff(k) - 1.0).abs() < 1e-14);
        }

        // 4. ln(1 + x) at x0 = 0: c_k = (-1)^(k-1) / k for k >= 1.
        let lg = Taylor::<f64, 11>::variable(0.0).ln_1p();

        for k in 1..11 {
            let sign = if k % 2 == 1 { 1.0 } else { -1.0 };
            let exact_c = sign / (k as f64);
            assert!((lg.coeff(k) - exact_c).abs() < 1e-14);
        }

        // 5. sqrt(x) and powf(0.5) agree across all 10 derivatives.
        let t_sqrt = Taylor::<f64, 11>::variable(2.5).sqrt();
        let t_pow = Taylor::<f64, 11>::variable(2.5).powf(0.5);

        for k in 0..11 {
            assert!((t_sqrt.coeff(k) - t_pow.coeff(k)).abs() < 1e-14);
        }

        // 6. atan(x) at x0 = 0: c_{2m+1} = (-1)^m / (2m+1), c_{2m} = 0.
        let at = Taylor::<f64, 10>::variable(0.0).atan();

        for k in 0..10 {
            let exact_c = if k % 2 == 0 {
                0.0
            } else {
                let m = (k - 1) / 2;
                (if m % 2 == 0 { 1.0 } else { -1.0 }) / (k as f64)
            };
            assert!((at.coeff(k) - exact_c).abs() < 1e-14);
        }

        // 7. Composition identities: exp(ln(x)) == x, sin(asin(x)) == x, tan(atan(x)) == x.
        let x = Taylor::<f64, 10>::variable(0.4);
        let comp1 = x.ln().exp();
        let comp2 = x.asin().sin();
        let comp3 = x.atan().tan();

        for k in 0..10 {
            let exact_c = match k {
                0 => 0.4,
                1 => 1.0,
                _ => 0.0,
            };
            assert!((comp1.coeff(k) - exact_c).abs() < 1e-13);
            assert!((comp2.coeff(k) - exact_c).abs() < 1e-13);
            assert!((comp3.coeff(k) - exact_c).abs() < 1e-13);
        }
    }
}

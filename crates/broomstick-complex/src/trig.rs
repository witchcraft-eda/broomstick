//! Circular and hyperbolic functions of dimensionless complex numbers.

use core::f64::consts::{FRAC_PI_2, LN_2};

use broomstick_core::scaled::scaled_exp_product;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _};

use super::{Complex, Float};

impl<T: Float> Complex<T> {
    /// Sine of a complex angle in radians.
    #[inline]
    pub fn sin(self) -> Self {
        self.sin_cos().0
    }

    /// Cosine of a complex angle in radians.
    #[inline]
    pub fn cos(self) -> Self {
        self.sin_cos().1
    }

    /// Sine and cosine of a complex angle in radians, sharing the real functions.
    pub fn sin_cos(self) -> (Self, Self) {
        let (x, y) = (self.re, self.im);
        let (s, c) = x.sin_cos();

        if !x.is_finite() {
            if y.is_zero() {
                return (Self::new(s, y), Self::new(c, -y));
            }
            if y.is_infinite() {
                return (Self::new(s, y), Self::new(T::INFINITY, c));
            }

            return (Self::new(s, c), Self::new(c, s));
        }

        if x.is_zero() && y.is_nan() {
            return (Self::new(x, y), Self::new(y, x));
        }

        let (sh, ch) = (y.sinh(), y.cosh());

        if ch.is_infinite() {
            // At this magnitude the decaying exponential is negligible.
            // Scaling each component separately also preserves zero on the axes.
            let scale = |v: T| {
                if v.is_zero() {
                    v
                } else {
                    scaled_exp_product(y.abs(), v, T::exp, -1)
                }
            };

            let (s, c) = (scale(s), scale(c));
            let sign = T::ONE.copysign(y);
            return (Self::new(s, c * sign), Self::new(c, -s * sign));
        }

        (Self::new(s * ch, c * sh), Self::new(c * ch, -s * sh))
    }

    /// Tangent of a complex angle in radians.
    pub fn tan(self) -> Self {
        let (x, y) = (self.re, self.im);

        if y.is_zero() {
            if !x.is_finite() {
                return Self::new(T::NAN, T::NAN);
            }

            return Self::new(x.tan(), y);
        }
        if x.is_zero() || (y.is_infinite() && !x.is_finite()) {
            return Self::new(T::ZERO.copysign(x), y.tanh());
        }

        // Divide numerator and denominator by cosh(y)^2. This stays
        // bounded for large |y| and avoids subtracting near-equals at poles.
        let (s, c) = x.sin_cos();
        let t = y.tanh();
        let h = y.cosh().recip();
        let d = (c * h).mul_add(c * h, t * t);

        Self::new((s * h) * (c * h) / d, t / d)
    }

    // Swapping components computes i * conj(z). This lets the odd functions
    // share one implementation across both families, including signed zeros.
    #[inline]
    fn swapped(self) -> Self {
        Self::new(self.im, self.re)
    }

    /// Hyperbolic sine.
    #[inline]
    pub fn sinh(self) -> Self {
        self.sinh_cosh().0
    }

    /// Hyperbolic cosine.
    #[inline]
    pub fn cosh(self) -> Self {
        self.sinh_cosh().1
    }

    /// Hyperbolic sine and cosine, sharing the trigonometric evaluations.
    #[inline]
    pub fn sinh_cosh(self) -> (Self, Self) {
        let (s, c) = self.swapped().sin_cos();
        (s.swapped(), c.conj())
    }

    /// Hyperbolic tangent. Approaches ±1 as the real part tends to ±infinity.
    #[inline]
    pub fn tanh(self) -> Self {
        self.swapped().tan().swapped()
    }

    /// Principal inverse sine in radians. The real part lies in `[-π/2, π/2]`.
    /// On the real cuts outside `[-1, 1]`, the imaginary sign selects the side.
    pub fn asin(self) -> Self {
        let (x, y) = (self.re.to_f64(), self.im.to_f64());

        if x == 0.0 {
            return Self::new(self.re, self.im.asinh());
        }

        let (opposite, height) = inverse_triangle(x.abs(), y.abs());

        Self::new(
            T::from_f64(x.atan2(opposite)),
            T::from_f64(height.copysign(y)),
        )
    }

    /// Principal inverse cosine in radians. The real part lies in `[0, π]`.
    /// The imaginary part has the opposite sign to the input's imaginary part.
    pub fn acos(self) -> Self {
        let (x, y) = (self.re.to_f64(), self.im.to_f64());
        let (opposite, height) = inverse_triangle(x.abs(), y.abs());

        let angle = if x == 0.0 {
            FRAC_PI_2
        } else {
            opposite.atan2(x)
        };

        Self::new(T::from_f64(angle), T::from_f64(height.copysign(-y)))
    }

    /// Principal inverse tangent in radians, with poles at `±i`.
    /// On the imaginary cuts the sign of the real part selects the side.
    #[inline]
    pub fn atan(self) -> Self {
        self.swapped().atanh().swapped()
    }

    /// Principal inverse hyperbolic sine, with imaginary part in `[-π/2, π/2]`.
    #[inline]
    pub fn asinh(self) -> Self {
        self.swapped().asin().swapped()
    }

    /// Principal inverse hyperbolic cosine, with nonnegative real part and
    /// imaginary part in `[-π, π]`. The cut runs along the real axis up to one.
    pub fn acosh(self) -> Self {
        let (x, y) = (self.re.to_f64(), self.im.to_f64());
        let (opposite, height) = inverse_triangle(x.abs(), y.abs());

        Self::new(
            T::from_f64(height),
            T::from_f64(opposite.atan2(x).copysign(y)),
        )
    }

    /// Principal inverse hyperbolic tangent, with poles at `±1`.
    /// On the real cuts the sign of the imaginary part selects the side.
    pub fn atanh(self) -> Self {
        let (x, y) = (self.re.to_f64(), self.im.to_f64());

        if x == 0.0 {
            return Self::new(self.re, self.im.atan());
        }

        let (a, b) = (x.abs(), y.abs());

        if a.is_infinite() || b.is_infinite() {
            let angle = if y.is_nan() { y } else { FRAC_PI_2.copysign(y) };
            return Self::new(T::ZERO.copysign(self.re), T::from_f64(angle));
        }

        if x.is_nan() || y.is_nan() {
            return Self::new(T::NAN, T::NAN);
        }
        if a == 1.0 && b == 0.0 {
            return Self::new(T::INFINITY.copysign(self.re), self.im);
        }

        // The real part is half the log ratio of distances to -1 and 1.
        // Use log1p for nearby distances and avoid squaring extreme inputs.
        let scale = a.max(b);
        let (re, im) = if scale > f64::MAX.sqrt() / 2.0 {
            let (u, v) = (a / scale, b / scale);
            let scaled_norm_sq = u * u + v * v;

            ((u / scaled_norm_sq) / scale, FRAC_PI_2)
        } else {
            let delta = 1.0 - a;
            let re = if a == 1.0 && b < f64::EPSILON {
                0.5 * (LN_2 - b.ln())
            } else {
                let distance_sq = delta.mul_add(delta, b * b);
                0.25 * (4.0 * a / distance_sq).ln_1p()
            };

            let one_minus_norm_sq = (-b).mul_add(b, delta * (1.0 + a));
            let im = 0.5 * (2.0 * b).atan2(one_minus_norm_sq);

            (re, im)
        };

        Self::new(T::from_f64(re.copysign(x)), T::from_f64(im.copysign(y)))
    }
}

// For acos(x + iy) = u - iv in the first quadrant, return sin(u) cosh(v)
// and v. Then atan2(sin(u) cosh(v), x) recovers u even very close to a cut.
// The half-angle factors sqrt(1 ± z) avoid cancellation near z = ±1.
fn inverse_triangle(x: f64, y: f64) -> (f64, f64) {
    if x.max(y) > f64::EPSILON.sqrt().recip() {
        // At large magnitudes the relative correction is O(1 / |z|²).
        // ln() also handles a magnitude larger than the largest finite float.
        return (y, Complex::new(x, y).ln().re + LN_2);
    }

    if y.is_subnormal() && x != 1.0 {
        // The small components of the two square roots could each round to
        // zero. Use the limiting slope at the real axis before that happens.
        let slope = ((1.0 - x).abs() * (1.0 + x)).sqrt();

        return if x < 1.0 {
            (slope, y / slope)
        } else {
            (y * (x / slope), x.acosh())
        };
    }

    let p = Complex::new(1.0 + x, y).sqrt();
    let q = Complex::new(1.0 - x, y).sqrt();

    let opposite = p.re * q.re + p.im * q.im;
    let height = (p.re * q.im + p.im * q.re).asinh();

    (opposite, height)
}

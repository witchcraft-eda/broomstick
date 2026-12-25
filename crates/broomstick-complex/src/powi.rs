//! Integer powers of complex numbers.

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Elementary as _;
use broomstick_core::Scaled;
use broomstick_core::compensated::DoubleDouble;

use super::{Complex, Float, Zero};

// Read the positive integer directly from its binary64 representation. The
// implicit leading one supplies the first factor. Beyond the 52 stored bits
// all remaining digits are zero, even when n is too large for a u64.
fn pow_by_squaring<V: Copy>(base: V, n: f64, multiply: impl Fn(V, V) -> V) -> V {
    debug_assert!(n >= 1.0 && n.fract() == 0.0);

    let squares = (n.to_bits() >> 52) - 1023;
    let mut bits = n.to_bits() << 12;
    let mut result = base;

    for _ in 0..squares {
        result = multiply(result, result);

        if bits >> 63 != 0 {
            result = multiply(result, base);
        }

        bits <<= 1;
    }

    result
}

fn compensated_product<F: Copy + core::ops::Neg<Output = F>>(
    a: Complex<F>,
    b: Complex<F>,
    product_sum: impl Fn(F, F, F, F) -> F,
) -> Complex<F> {
    let re = product_sum(a.re, b.re, -a.im, b.im);
    let im = product_sum(a.re, b.im, a.im, b.re);

    Complex::new(re, im)
}

impl<T: Float> Complex<T> {
    /// Raise this number to an integer power. A zero exponent returns one.
    ///
    /// Repeated squaring retains a rounding correction for each component,
    /// including during reciprocation for negative powers.
    pub fn powi(self, exponent: i32) -> Self {
        match exponent {
            0 => Self::ONE,
            1 => self,
            -1 => self.recip(),
            _ => self.pow_integer(f64::from(exponent)),
        }
    }

    // Shared with powf for integral exponents beyond the i32 range.
    pub(super) fn pow_integer(self, exponent: f64) -> Self {
        let axis_power = |x: T| T::from_f64(x.to_f64().powf(exponent));

        if self.im.is_zero() {
            let re = axis_power(self.re);

            if self.re.is_nan() {
                return Self::new(re, re);
            }

            let odd_power = (exponent * 0.5).fract() != 0.0;
            let flip_im = (exponent < 0.0) ^ (self.re.is_sign_negative() && !odd_power);
            return Self::new(re, if flip_im { -self.im } else { self.im });
        }

        if self.re.is_zero() {
            let val = axis_power(self.im);

            if self.im.is_nan() {
                return Self::new(val, val);
            }

            return Self::quarter_turn(val, self.re, self.im, exponent);
        }

        // A single square is already compensated and range checked.
        if exponent == 2.0 {
            return self * self;
        }

        let n = exponent.abs();

        if !self.is_finite() {
            let base = if exponent < 0.0 { self.recip() } else { self };
            return pow_by_squaring(base, n, |x, y| x * y);
        }

        // A subnormal component has no room for a full correction. It may
        // grow back into the normal range over the course of the power.
        let z = self.map(T::to_f64);

        if z.re.is_subnormal() || z.im.is_subnormal() {
            return self.powi_scaled(exponent);
        }

        let mut base = z.map(DoubleDouble::from);

        if exponent < 0.0 {
            let norm_sq = base.re * base.re + base.im * base.im;

            if !norm_sq.rounded().is_normal() {
                return self.powi_scaled(exponent);
            }

            base = Complex::new(base.re / norm_sq, -base.im / norm_sq);
        }

        let power = pow_by_squaring(base, n, |a, b| {
            compensated_product(a, b, DoubleDouble::product_sum)
        });
        let result = power.map(DoubleDouble::rounded);

        if result.is_finite() && !result.is_zero() {
            return result.map(T::from_f64);
        }

        self.powi_scaled(exponent)
    }

    // Multiplication by i^n is a rotation even when the magnitude has
    // overflowed. Avoid both argument reduction and multiplying zero by infinity,
    // while retaining signed zeros from the first-order n * (i y)^(n-1) * x term.
    fn quarter_turn(value: T, re_zero: T, im: T, exponent: f64) -> Self {
        let pos_exp = exponent > 0.0;
        let same_sign = re_zero.is_sign_negative() == im.is_sign_negative();
        let even_im = if same_sign { T::ZERO } else { -T::ZERO };

        match exponent.rem_euclid(4.0) as i32 {
            0 => Self::new(value, if pos_exp { -even_im } else { even_im }),
            1 => Self::new(if pos_exp { re_zero } else { -re_zero }, value),
            2 => Self::new(-value, if pos_exp { even_im } else { -even_im }),
            _ => Self::new(if pos_exp { -re_zero } else { re_zero }, -value),
        }
    }

    // A component that overflows during squaring can later be multiplied by
    // a tiny value. Keep independent exponents until the final rounding.
    #[cold]
    fn powi_scaled(self, exponent: f64) -> Self {
        let (power, shift) = self.integer_power_parts(exponent);

        power.map(|x| T::from_f64(x.rounded_with_shift(shift)))
    }

    pub(super) fn integer_power_parts(self, exponent: f64) -> (Complex<Scaled<DoubleDouble>>, i32) {
        let mut base = self.map(|x| Scaled::wide(Scaled::new(x.to_f64())));

        if exponent < 0.0 {
            let norm_sq = Scaled::product_sum(base.re, base.re, base.im, base.im);
            base.re = base.re.wide_quotient(norm_sq);
            base.im = -base.im.wide_quotient(norm_sq);
        }

        // Factor out a common scale after every multiplication. Only the
        // shared exponent can saturate, leaving the component ratio intact.
        pow_by_squaring((base, 0_i32), exponent.abs(), |(a, ae), (b, be)| {
            let product = compensated_product(a, b, Scaled::product_sum);
            let shift = product.re.common_exponent(product.im);
            let scale = ae.saturating_add(be).saturating_add(shift);

            (product.map(|x| x.shifted(-shift)), scale)
        })
    }
}

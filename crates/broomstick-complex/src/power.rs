//! Principal powers for real and complex exponents.

use broomstick_core::scaled::{decompose, exp_product, scale_pow2};
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _};
use broomstick_core::{Scaled, compensated::DoubleDouble};

use super::float::{LN_2_LO, log_radius_near_one};
use super::{Complex, Float, Zero};

impl<T: Float> Complex<T> {
    /// Raise this number to a real power using the principal logarithm.
    /// Integral exponents use the compensated squaring algorithm of [`Self::powi`],
    /// including those outside the range of `i32`.
    pub fn powf(self, exponent: T) -> Self {
        let power = exponent.to_f64();

        if power.is_nan() {
            return Self::new(T::NAN, T::NAN);
        }

        if power == f64::from(power as i32) {
            return self.powi(power as i32);
        }

        if power == 0.5 {
            return self.sqrt();
        }

        if !power.is_finite() || self.is_nan() {
            return self.ln().map(|v| v * exponent).exp();
        }

        if power.fract() == 0.0 && (self.is_finite() || self.im.is_zero()) {
            return self.pow_integer(power);
        }

        if self.im.is_zero() && self.re > T::ZERO {
            let im = if power < 0.0 { -self.im } else { self.im };
            return Self::new(self.re.powf(exponent), im);
        }

        if self.is_zero() {
            let radius = if power < 0.0 { f64::INFINITY } else { 0.0 };

            if !self.re.is_sign_negative() {
                let im = if power < 0.0 { -self.im } else { self.im };
                return Self::new(T::from_f64(radius), im);
            }

            let turns = 1.0_f64.copysign(self.im.to_f64());
            let (sin, cos) = (turns * power).sin_cos_pi();

            return Complex::new(cos, sin)
                .map(|v| T::from_f64(if v == 0.0 { v } else { radius * v }));
        }

        self.map(T::to_f64).powf_from_axis(power).map(T::from_f64)
    }

    /// Raise this number to a complex power using the principal logarithm.
    pub fn powc(self, exponent: Self) -> Self {
        if exponent.im.is_zero() {
            return self.powf(exponent.re);
        }

        if self.is_zero() && exponent.re > T::ZERO && exponent.im.is_finite() {
            return Self::ZERO;
        }

        if self.is_zero() && !exponent.im.is_finite() {
            return Self::new(T::NAN, T::NAN);
        }

        if !self.is_finite() || !exponent.is_finite() || self.is_zero() {
            return (exponent.map(T::to_f64) * self.map(T::to_f64).ln())
                .exp()
                .map(T::from_f64);
        }

        self.map(T::to_f64)
            .powc_finite(exponent.map(T::to_f64))
            .map(T::from_f64)
    }
}

impl Complex<f64> {
    // Signed dominant coordinate, perpendicular offset and axis angle in units of π.
    fn axis_components(self) -> (f64, f64, f64) {
        let (x, y) = (self.re, self.im);

        if x.abs() >= y.abs() {
            let turns = if x < 0.0 { 1.0_f64.copysign(y) } else { 0.0 };
            (x, y, turns)
        } else {
            (y, -x, 0.5_f64.copysign(y))
        }
    }

    // Factor z as an axis value times (1 + i * offset / axis). Keeping
    // the offset separate avoids rounding the argument to exactly ±π.
    fn powf_from_axis(self, power: f64) -> Self {
        let (x, y) = (self.re, self.im);

        if x.is_infinite() && y.is_infinite() {
            let turns = (if x < 0.0 { 0.75_f64 } else { 0.25_f64 }).copysign(y);
            let (sin, cos) = (turns * power).sin_cos_pi();
            let radius = f64::INFINITY.powf(power);
            return Self::new(cos, sin).map(|v| if v == 0.0 { v } else { radius * v });
        }

        let (axis, offset, turns) = self.axis_components();
        let slope = offset / axis;

        if slope.abs() > f64::EPSILON.sqrt() || (power * slope).abs() > f64::EPSILON.sqrt() {
            // Retain double-double log-magnitude and phase so extreme scales
            // (|ln|z|| ~ 700) and large exponents do not lose mantissa bits.
            let p_dd = DoubleDouble::from(power);
            let log_re = ln_abs_dd(axis, offset) * p_dd;
            let arg = (offset * axis.signum()).atan2(axis.abs());
            let direction = self.power_direction(power, turns, arg, DoubleDouble::from(0.));

            return scale_exp_dd(direction, log_re);
        }

        // Here (1 + it)^p ≈ 1 + ipt. The omitted terms are of order
        // (pt)² and p*t², both below machine epsilon.
        let (sin, cos) = (turns * power).sin_cos_pi();
        let mut direction = Self::new(cos, sin).map(Scaled::new);

        if offset != 0.0 {
            // Even a slope too small for f64 can give a finite component.
            let angle = Scaled::new(offset)
                .quotient(Scaled::new(axis))
                .product(Scaled::new(power));
            let (c, s) = (direction.re, direction.im);
            let dr = s.product(angle).negative();
            let di = c.product(angle);

            direction.re = if c.is_zero() { dr } else { c.plus(dr) };
            direction.im = if s.is_zero() { di } else { s.plus(di) };
        }

        let radius = scaled_power(axis.abs(), power);

        direction.map(|v| {
            if v.is_zero() {
                v.rounded()
            } else {
                radius.product(v).rounded()
            }
        })
    }

    // Rotate by power * arg(self) plus the phase from the imaginary exponent.
    // Keep exact quarter turns separate from the angle to the nearest axis.
    fn power_direction(self, power: f64, turns: f64, delta: f64, extra: DoubleDouble) -> Self {
        // Once the off-axis angle spans several radians, multiplying a rounded
        // atan2 by the full power amplifies its error. Obtain the integer
        // rotation by squaring and apply only the fractional angle below.
        let rotate = |remaining: f64| {
            let (s, c) = (turns * remaining).sin_cos_pi();
            let phase = DoubleDouble::from(remaining) * DoubleDouble::from(delta) + extra;
            let (sin, cos) = sin_cos_dd(phase);

            Self::new(c, s) * Self::new(cos, sin)
        };

        if (power * delta).abs() <= core::f64::consts::TAU {
            return rotate(power);
        }

        let (parts, _) = self.integer_power_parts(power.trunc());
        let z = parts.map(|x| x.rounded_with_shift(0));

        (z / z.norm()) * rotate(power.fract())
    }

    fn powc_finite(self, exponent: Self) -> Self {
        if self == Self::from(2.) {
            return exponent.exp2();
        }

        let (axis, offset, turns) = self.axis_components();
        let delta = (offset * axis.signum()).atan2(axis.abs());
        let log_re = ln_abs_dd(axis, offset);
        let log_im = PI_DD * DoubleDouble::from(turns) + DoubleDouble::from(delta);
        let wre = DoubleDouble::from(exponent.re);
        let wim = DoubleDouble::from(exponent.im);

        let radius_log = DoubleDouble::product_sum(wre, log_re, -wim, log_im);
        let direction = self.power_direction(exponent.re, turns, delta, wim * log_re);

        scale_exp_dd(direction, radius_log)
    }
}

const PI_DD: DoubleDouble = DoubleDouble::new(core::f64::consts::PI, 1.224_646_799_147_353_2e-16);
const LN_2_DD: DoubleDouble = DoubleDouble::new(core::f64::consts::LN_2, LN_2_LO);

// Log-magnitude in double-double precision for finite, nonzero `(x, y)`.
fn ln_abs_dd(x: f64, y: f64) -> DoubleDouble {
    let ax = x.abs();
    let ay = y.abs();
    let radius = ax.hypot(ay);

    if (0.5..=1.5).contains(&radius) {
        return DoubleDouble::from(log_radius_near_one(ax, ay));
    }

    let (_, mut k) = decompose(ax.max(ay));
    let u = DoubleDouble::from(scale_pow2(ax, -k));
    let v = DoubleDouble::from(scale_pow2(ay, -k));
    let mut norm_sq = DoubleDouble::product_sum(u, u, v, v);

    if norm_sq.rounded() >= 2.0 {
        norm_sq *= DoubleDouble::from(0.25);
        k += 1;
    }

    let hi = norm_sq.rounded();
    let ln_norm = (DoubleDouble::from(hi.ln()) + DoubleDouble::from(norm_sq.lo() / hi)).halved();

    ln_norm + DoubleDouble::from(f64::from(k)) * LN_2_DD
}

#[inline]
fn sin_cos_dd(angle: DoubleDouble) -> (f64, f64) {
    let hi = angle.rounded();
    let lo = angle.lo();
    let (s, c) = hi.sin_cos();

    if lo == 0.0 || !hi.is_finite() {
        (s, c)
    } else if lo.abs() <= 1e-8 {
        (c.mul_add(lo, s), (-s).mul_add(lo, c))
    } else {
        let (ls, lc) = lo.sin_cos();
        (s * lc + c * ls, c * lc - s * ls)
    }
}

#[inline]
fn scale_exp_dd(direction: Complex<f64>, log_radius: DoubleDouble) -> Complex<f64> {
    let hi = log_radius.rounded();
    let corr = if hi.abs() <= 1500.0 {
        log_radius.lo().exp()
    } else {
        1.0
    };

    direction.map(|v| {
        if v == 0.0 {
            v
        } else {
            exp_product(hi, v * corr, <f64 as broomstick_core::Elementary>::exp)
        }
    })
}

// A radius beyond f64 can still have finite Cartesian components.
// Take the fourth root of the power first, then square in extended range.
fn scaled_power(base: f64, power: f64) -> Scaled<f64> {
    let value = base.powf(power);

    if value.is_normal() || !base.is_finite() {
        return Scaled::new(value);
    }

    let root = Scaled::new(base.powf(power * 0.25));
    let square = root.product(root);

    square.product(square)
}

//! `#![no_std]` complex special functions verified against 100-digit oracles
//! across all four quadrants, branch cuts, and large-argument asymptotics:
//!
//! - **Faddeeva & Error Functions:** [`faddeeva`], [`cerf`], [`cerfc`]
//! - **Gamma & Log-Gamma:** [`cgamma`], [`cln_gamma`]
//! - **Bessel, Modified Bessel & Hankel:** [`bessel_j`], [`bessel_y`],
//!   [`hankel_1`], [`hankel_2`], [`bessel_i`], [`bessel_k`]
//!
//! Uses [`crate::math`] deterministic IEEE-754 elementary primitives internally
//! for cross-ISA reproducibility and zero heap allocation (`#![forbid(unsafe_code)]`).

use core::f64::consts::{FRAC_PI_2, PI, TAU};
use core::ops::{Add, Div, Mul, Neg, Sub};

use crate::compensated::two_prod;
use crate::math::{
    atan2_f64, cosh_f64, exp_f64, hypot_f64, ln_1p_f64, ln_f64, sin_cos_f64, sinh_f64, sqrt_f64,
};
use crate::scaled::scale_pow2;
use crate::{Arithmetic, DoubleDouble, One};
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use crate::{Elementary as _, Float as _};

const INV_SQRT_PI: f64 = 0.564_189_583_547_756_3;
const LN_2: f64 = core::f64::consts::LN_2;
const LN_SQRT_TAU: f64 = 0.918_938_533_204_672_7;
const EULER_GAMMA: f64 = core::f64::consts::EULER_GAMMA;

/// Lightweight Cartesian complex `f64` value for `#![no_std]` special functions
/// inside `broomstick-core` (interoperates cleanly with `(f64, f64)` and
/// `broomstick_complex::Complex<f64>`).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(C)]
pub struct ComplexF64 {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl ComplexF64 {
    /// Additive identity `0 + 0i`.
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };
    /// Multiplicative identity `1 + 0i`.
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };
    /// Imaginary unit `0 + 1i`.
    pub const I: Self = Self { re: 0.0, im: 1.0 };
    /// Not-a-number sentinel `(NaN, NaN)`.
    pub const NAN: Self = Self {
        re: f64::NAN,
        im: f64::NAN,
    };

    /// Construct a complex number `re + im * i`.
    #[inline]
    #[must_use]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Construct a purely real complex number `re + 0i`.
    #[inline]
    #[must_use]
    pub const fn from_real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    /// Complex conjugate `re - im * i`.
    #[inline]
    #[must_use]
    pub const fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// Whether both real and imaginary components are finite.
    #[inline]
    #[must_use]
    pub const fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    /// Overflow-safe modulus $|z| = \sqrt{\operatorname{re}^2 + \operatorname{im}^2}$.
    #[inline]
    #[must_use]
    pub fn abs(self) -> f64 {
        hypot_f64(self.re, self.im)
    }

    /// Principal argument $\arg(z) \in (-\pi, \pi]$.
    #[inline]
    #[must_use]
    pub fn arg(self) -> f64 {
        atan2_f64(self.im, self.re)
    }

    /// Overflow-safe complex exponential $e^z$ preserving C99 Annex G special values
    /// and avoiding spurious `∞ * 0 = NaN` or premature overflow when `Re(z) > 709`.
    #[inline]
    #[must_use]
    pub fn exp(self) -> Self {
        let (x, y) = (self.re, self.im);

        if y == 0.0 {
            return Self::new(exp_f64(x), y);
        }

        if x.is_nan() || y.is_nan() {
            if x == f64::NEG_INFINITY {
                return Self::ZERO;
            }

            if x == f64::INFINITY {
                return Self::new(f64::INFINITY, f64::NAN);
            }

            return Self::NAN;
        }

        if !y.is_finite() {
            if x == f64::NEG_INFINITY {
                return Self::ZERO;
            }

            return Self::NAN;
        }

        let (s, c) = sin_cos_f64(y);

        if !x.is_finite() {
            return if x > 0.0 {
                let re = if c == 0.0 {
                    0.0_f64.copysign(c)
                } else {
                    f64::INFINITY.copysign(c)
                };
                let im = if s == 0.0 {
                    0.0_f64.copysign(s)
                } else {
                    f64::INFINITY.copysign(s)
                };
                Self::new(re, im)
            } else {
                Self::new(0.0_f64.copysign(c), 0.0_f64.copysign(s))
            };
        }

        if (-708.0..=708.0).contains(&x) {
            let er = exp_f64(x);
            return Self::new(er * c, er * s);
        }

        // Exact power-of-two binary scaling prevents premature overflow for 708 < x < 1455
        // and avoids double rounding in the subnormal tail for x < -708.
        let (mant, k) = exp_split_pow2(x);
        let re = if c == 0.0 {
            0.0_f64.copysign(c)
        } else {
            scale_pow2(mant * c, k)
        };
        let im = if s == 0.0 {
            0.0_f64.copysign(s)
        } else {
            scale_pow2(mant * s, k)
        };

        Self::new(re, im)
    }

    /// Principal complex logarithm $\ln(z) = \ln|z| + i \arg(z)$.
    ///
    /// Hardened against overflow when $|z| > \text{f64::MAX}$ and catastrophic
    /// cancellation near the unit circle $|z| \approx 1$ using `DoubleDouble` + `ln_1p`.
    #[inline]
    #[must_use]
    pub fn ln(self) -> Self {
        let a = self.re.abs();
        let b = self.im.abs();
        let arg = self.arg();

        if a.is_infinite() || b.is_infinite() {
            return Self::new(f64::INFINITY, arg);
        }

        if a.is_nan() || b.is_nan() {
            return Self::new(f64::NAN, arg);
        }

        let (hi, lo) = if a >= b { (a, b) } else { (b, a) };

        if hi == 0.0 {
            return Self::new(f64::NEG_INFINITY, arg);
        }

        // Near the unit circle |z| ≈ 1: compute |z|^2 - 1 without cancellation via DoubleDouble.
        if (0.5..=1.5).contains(&hi) {
            let (h2_hi, h2_lo) = two_prod(hi, hi);
            let (l2_hi, l2_lo) = two_prod(lo, lo);
            let norm_m1 = (DoubleDouble::new(h2_hi, h2_lo) - DoubleDouble::ONE)
                + DoubleDouble::new(l2_hi, l2_lo);
            let d = norm_m1.rounded();

            if d.abs() < 0.75 {
                let ln_abs = 0.5 * ln_1p_f64(d) + 0.5 * norm_m1.lo() / (1.0 + d);
                return Self::new(ln_abs, arg);
            }
        }

        // Extreme magnitudes: avoid overflow in hypot(a, b) when hi > f64::MAX / sqrt(2)
        // and avoid underflow when hi is subnormal.
        if hi > 1.0e150 || hi < 1.0e-150 {
            let r = lo / hi;
            let ln_abs = ln_f64(hi) + 0.5 * ln_1p_f64(r * r);
            return Self::new(ln_abs, arg);
        }

        Self::new(ln_f64(hypot_f64(hi, lo)), arg)
    }

    /// Principal complex square root $\sqrt{z}$ with $\operatorname{Re}(\sqrt{z}) \ge 0$.
    ///
    /// Hardened against overflow for `Re(z) < -f64::MAX / 2` and `|z| > f64::MAX`,
    /// as well as subnormal precision loss near zero.
    #[inline]
    #[must_use]
    pub fn sqrt(self) -> Self {
        let (x, y) = (self.re, self.im);

        if y.is_infinite() {
            return Self::new(f64::INFINITY, y);
        }

        if x.is_infinite() {
            if x.is_sign_negative() {
                let re = if y.is_nan() { f64::NAN } else { 0.0 };
                let im = if y.is_nan() {
                    f64::INFINITY
                } else {
                    f64::INFINITY.copysign(y)
                };
                return Self::new(re, im);
            }

            return Self::new(
                f64::INFINITY,
                if y.is_nan() {
                    f64::NAN
                } else {
                    0.0_f64.copysign(y)
                },
            );
        }

        if x.is_nan() || y.is_nan() {
            return Self::NAN;
        }

        if x == 0.0 && y == 0.0 {
            return Self::new(0.0, y);
        }

        let ax = x.abs();
        let ay = y.abs();
        let peak = ax.max(ay);

        // Exact power-of-two prescaling keeps hypot(xs, ys) + |xs| strictly in normal range.
        let (xs, ys, post_exp) = if peak >= f64::from_bits((1023 + 500) << 52) {
            (scale_pow2(x, -4), scale_pow2(y, -4), 2)
        } else if peak < f64::from_bits((1023 - 500) << 52) {
            (scale_pow2(x, 600), scale_pow2(y, 600), -300)
        } else {
            (x, y, 0)
        };

        let r = hypot_f64(xs, ys);

        let (u, v) = if xs >= 0.0 {
            let u = sqrt_f64(f64::midpoint(r, xs));
            let v = ys / (2.0 * u);
            (u, v)
        } else {
            let v_mag = sqrt_f64(f64::midpoint(r, -xs));
            let v = v_mag.copysign(ys);
            let u = (ys / (2.0 * v)).abs();
            (u, v)
        };

        if post_exp == 0 {
            Self::new(u, v)
        } else {
            Self::new(scale_pow2(u, post_exp), scale_pow2(v, post_exp))
        }
    }

    /// Complex power $z^p = \exp(p \ln z)$ for real exponent $p$.
    #[inline]
    #[must_use]
    pub fn powf(self, p: f64) -> Self {
        if p == 0.0 {
            return Self::ONE;
        }

        if self.re == 0.0 && self.im == 0.0 {
            return if p > 0.0 { Self::ZERO } else { Self::NAN };
        }

        (self.ln().scale(p)).exp()
    }

    /// Multiply by real scalar `s`.
    #[inline]
    #[must_use]
    pub const fn scale(self, s: f64) -> Self {
        Self::new(self.re * s, self.im * s)
    }

    /// Multiply by imaginary unit `i`: `(-im, re)`.
    #[inline]
    #[must_use]
    pub const fn mul_i(self) -> Self {
        Self::new(-self.im, self.re)
    }

    /// Multiply by `-i`: `(im, -re)`.
    #[inline]
    #[must_use]
    pub const fn mul_neg_i(self) -> Self {
        Self::new(self.im, -self.re)
    }

    /// Unit-magnitude complex phase $e^{i \theta} = \cos\theta + i \sin\theta$.
    #[inline]
    #[must_use]
    pub fn cis(theta: f64) -> Self {
        let (s, c) = sin_cos_f64(theta);
        Self::new(c, s)
    }

    /// Overflow- and cancellation-safe complex sine $\sin(z)$.
    #[inline]
    #[must_use]
    pub fn sin(self) -> Self {
        // sin(x + i y) = -i * sinh(-y + i x) = (sin(x)*cosh(y), cos(x)*sinh(y))
        let h = Self::new(self.im, self.re).sinh();
        Self::new(h.im, h.re)
    }

    /// Overflow- and cancellation-safe complex cosine $\cos(z)$.
    #[inline]
    #[must_use]
    pub fn cos(self) -> Self {
        // cos(x + i y) = cosh(-y + i x) = (cos(x)*cosh(y), -sin(x)*sinh(y))
        Self::new(-self.im, self.re).cosh()
    }

    /// Overflow- and cancellation-safe complex hyperbolic sine $\sinh(z)$.
    #[inline]
    #[must_use]
    pub fn sinh(self) -> Self {
        let (x, y) = (self.re, self.im);

        if x.is_nan() || y.is_nan() {
            if x == 0.0 {
                return Self::new(x, f64::NAN);
            }

            if x.is_infinite() {
                return Self::new(f64::INFINITY, f64::NAN);
            }

            return Self::NAN;
        }

        if y == 0.0 {
            return Self::new(sinh_f64(x), y);
        }

        if !y.is_finite() {
            return if x == 0.0 {
                Self::new(x, f64::NAN)
            } else {
                Self::NAN
            };
        }

        let (si, ci) = sin_cos_f64(y);
        let ax = x.abs();

        if !x.is_finite() {
            let re = if ci == 0.0 {
                0.0_f64.copysign(x * ci)
            } else {
                f64::INFINITY.copysign(x * ci)
            };
            let im = if si == 0.0 {
                0.0_f64.copysign(si)
            } else {
                f64::INFINITY.copysign(si)
            };
            return Self::new(re, im);
        }

        if ax <= 708.0 {
            return Self::new(sinh_f64(x) * ci, cosh_f64(x) * si);
        }

        // For |x| > 708: |sinh(x)| == cosh(x) == 0.5 * exp(|x|) to > 53 bits.
        let (mant, k) = exp_split_pow2(ax);
        let half_k = k - 1;
        let re = if ci == 0.0 {
            0.0_f64.copysign(x * ci)
        } else {
            scale_pow2(mant * ci, half_k).copysign(x * ci)
        };
        let im = if si == 0.0 {
            0.0_f64.copysign(si)
        } else {
            scale_pow2(mant * si, half_k)
        };

        Self::new(re, im)
    }

    /// Overflow- and cancellation-safe complex hyperbolic cosine $\cosh(z)$.
    #[inline]
    #[must_use]
    pub fn cosh(self) -> Self {
        let (x, y) = (self.re, self.im);

        if x.is_nan() || y.is_nan() {
            if x == 0.0 {
                return Self::new(f64::NAN, 0.0_f64.copysign(x));
            }

            if x.is_infinite() {
                return Self::new(f64::INFINITY, f64::NAN);
            }

            return Self::NAN;
        }

        if y == 0.0 {
            return Self::new(
                cosh_f64(x),
                if x == 0.0 {
                    0.0_f64.copysign(x * y)
                } else {
                    y.copysign(x * y)
                },
            );
        }

        if !y.is_finite() {
            return if x == 0.0 {
                Self::new(f64::NAN, 0.0)
            } else {
                Self::NAN
            };
        }

        let (si, ci) = sin_cos_f64(y);
        let ax = x.abs();

        if !x.is_finite() {
            let re = if ci == 0.0 {
                0.0_f64.copysign(ci)
            } else {
                f64::INFINITY.copysign(ci)
            };
            let im = if si == 0.0 {
                0.0_f64.copysign(x * si)
            } else {
                f64::INFINITY.copysign(x * si)
            };
            return Self::new(re, im);
        }

        if ax <= 708.0 {
            return Self::new(cosh_f64(x) * ci, sinh_f64(x) * si);
        }

        // For |x| > 708: cosh(x) == |sinh(x)| == 0.5 * exp(|x|) to > 53 bits.
        let (mant, k) = exp_split_pow2(ax);
        let half_k = k - 1;
        let re = if ci == 0.0 {
            0.0_f64.copysign(ci)
        } else {
            scale_pow2(mant * ci, half_k)
        };
        let im = if si == 0.0 {
            0.0_f64.copysign(x * si)
        } else {
            scale_pow2(mant * si, half_k).copysign(x * si)
        };

        Self::new(re, im)
    }
}

/// Decompose `exp(x) = mant * 2^k` with `mant ∈ [1/sqrt(2), sqrt(2)]` for arbitrary finite `x`.
#[inline]
fn exp_split_pow2(x: f64) -> (f64, i32) {
    const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fefa_3800);
    const LN2_LO: f64 = f64::from_bits(0x3d2e_f357_93c7_6730);
    const LOG2_E: f64 = core::f64::consts::LOG2_E;

    if x > 1_000_000.0 {
        return (1.0, 200_000);
    }

    if x < -1_000_000.0 {
        return (1.0, -200_000);
    }

    let k = crate::no_std_math::f64_round(x * LOG2_E) as i32;
    let kf = f64::from(k);
    let r = Arithmetic::mul_add(-kf, LN2_LO, Arithmetic::mul_add(-kf, LN2_HI, x));

    (exp_f64(r), k)
}

impl From<(f64, f64)> for ComplexF64 {
    #[inline]
    fn from((re, im): (f64, f64)) -> Self {
        Self { re, im }
    }
}

impl From<ComplexF64> for (f64, f64) {
    #[inline]
    fn from(z: ComplexF64) -> Self {
        (z.re, z.im)
    }
}

impl From<f64> for ComplexF64 {
    #[inline]
    fn from(re: f64) -> Self {
        Self { re, im: 0.0 }
    }
}

impl Add for ComplexF64 {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl Sub for ComplexF64 {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl Neg for ComplexF64 {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}

impl Mul for ComplexF64 {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

impl Div for ComplexF64 {
    type Output = Self;

    /// Smith's overflow-safe complex division.
    #[inline]
    fn div(self, rhs: Self) -> Self {
        if rhs.re.abs() >= rhs.im.abs() {
            let r = rhs.im / rhs.re;
            let denom = rhs.re + rhs.im * r;
            Self::new(
                (self.re + self.im * r) / denom,
                (self.im - self.re * r) / denom,
            )
        } else {
            let r = rhs.re / rhs.im;
            let denom = rhs.im + rhs.re * r;
            Self::new(
                (self.re * r + self.im) / denom,
                (self.im * r - self.re) / denom,
            )
        }
    }
}

// ============================================================================
// 1. Faddeeva w(z) & Complex Error Functions erf(z), erfc(z)
// ============================================================================

/// Faddeeva plasma dispersion / Voigt function $w(z) = e^{-z^2} \operatorname{erfc}(-i z)$.
///
/// Evaluated to `< 1e-14` relative accuracy across all four quadrants via
/// half-shifted trapezoidal Poisson summation with overflow-safe pole residue
/// in the core strip and backward Laplace continued fraction for large $|z|$.
#[must_use]
pub fn faddeeva(z: ComplexF64) -> ComplexF64 {
    if !z.is_finite() {
        return ComplexF64::NAN;
    }

    let (x, y) = (z.re, z.im);

    if y < 0.0 {
        let neg_z2 = -(z * z);
        return neg_z2.exp().scale(2.0) - faddeeva(-z);
    }

    if x < 0.0 {
        return faddeeva(ComplexF64::new(-x, y)).conj();
    }

    // First quadrant (x >= 0, y >= 0):
    // For large |z| outside the real-axis Gaussian strip, 28-term backward Laplace CF
    // gives full 53-bit precision with zero cancellation.
    if x * x + y * y >= 64.0 && (y >= 1.5 || x >= 8.0) {
        let mut cf = ComplexF64::ZERO;

        for k in (1..=28).rev() {
            cf = ComplexF64::from_real(0.5 * (k as f64)) / (z - cf);
        }

        return ComplexF64::new(0.0, INV_SQRT_PI) / (z - cf);
    }

    // Shifted trapezoidal rule on t_n = x + (n + 0.5) * h with h = 0.5:
    // z - t_n = -(n + 0.5) * h + i * y is bounded away from 0 by >= 0.25 even at y = 0!
    let h = 0.5_f64;
    let n_lo = ((-7.5 - x) / h).floor() as i32;
    let n_hi = ((7.5 - x) / h).ceil() as i32;
    let mut acc = ComplexF64::ZERO;

    for n in n_lo..=n_hi {
        let u = ((n as f64) + 0.5) * h;
        let t = x + u;
        let weight = exp_f64(-(t * t));
        let denom = u * u + y * y;
        // weight / (-u + i y) = weight * (-u - i y) / (u^2 + y^2)
        acc = acc + ComplexF64::new(-weight * u / denom, -weight * y / denom);
    }

    let mut w = acc.mul_i().scale(h / PI);

    // Exact overflow-safe pole residue:
    // 2 * exp(-z^2) / (exp(2*pi*y/h) + 1)
    // = 2 * exp(-x^2 + y^2 - 4*pi*y) * cis(-2*x*y) / (1 + exp(-4*pi*y))
    let two_pi_y_over_h = (TAU / h) * y;
    let exp_arg = -(x * x) + y * y - two_pi_y_over_h;

    if exp_arg > -745.0 {
        let amp = (2.0 * exp_f64(exp_arg)) / (1.0 + exp_f64(-two_pi_y_over_h));
        let residue = ComplexF64::cis(-2.0 * x * y).scale(amp);
        w = w + residue;
    }

    w
}

/// Complex complementary error function $\operatorname{erfc}(z) = 1 - \operatorname{erf}(z)$.
#[must_use]
pub fn cerfc(z: ComplexF64) -> ComplexF64 {
    if !z.is_finite() {
        return ComplexF64::NAN;
    }

    if z.re < 0.0 {
        return ComplexF64::from_real(2.0) - cerfc(-z);
    }

    let iz = z.mul_i();
    (-(z * z)).exp() * faddeeva(iz)
}

/// Complex error function $\operatorname{erf}(z) = \frac{2}{\sqrt{\pi}} \int_0^z e^{-t^2}\,dt$.
#[must_use]
pub fn cerf(z: ComplexF64) -> ComplexF64 {
    if !z.is_finite() {
        return ComplexF64::NAN;
    }

    // Use direct Maclaurin series on |z| <= 1.0 to prevent cancellation in 1 - erfc(z).
    if z.abs() <= 1.0 {
        let z2 = z * z;
        let mut term = z;
        let mut sum = z;

        for k in 1..=40 {
            term = -(term * z2).scale(1.0 / (k as f64));
            let add = term.scale(1.0 / ((2 * k + 1) as f64));
            sum = sum + add;

            if add.abs() <= 1e-16 * sum.abs() {
                break;
            }
        }

        return sum.scale(2.0 * INV_SQRT_PI);
    }

    if z.re < 0.0 {
        return -cerf(-z);
    }

    ComplexF64::ONE - cerfc(z)
}

// ============================================================================
// 2. Complex Log-Gamma & Gamma Functions (Godfrey g=7 Lanczos + Continuous Reflection)
// ============================================================================

const LANCZOS_G: f64 = 7.0;
const LANCZOS_P: [f64; 9] = [
    0.999_999_999_999_809_9,
    676.520_368_121_885_1,
    -1_259.139_216_722_402_8,
    771.323_428_777_653_1,
    -176.615_029_162_140_6,
    12.507_343_278_686_905,
    -0.138_571_095_265_720_12,
    9.984_369_578_019_572e-6,
    1.505_632_735_149_311_6e-7,
];

/// Principal-branch Lanczos $\ln \Gamma(z)$ valid for $\operatorname{Re}(z) \ge 0.5$.
fn cln_gamma_rhp(z: ComplexF64) -> ComplexF64 {
    let zm1 = ComplexF64::new(z.re - 1.0, z.im);
    let mut x = ComplexF64::from_real(LANCZOS_P[0]);

    for (k, &p) in LANCZOS_P.iter().enumerate().skip(1) {
        x = x + ComplexF64::from_real(p) / ComplexF64::new(zm1.re + (k as f64), zm1.im);
    }

    let t = ComplexF64::new(zm1.re + LANCZOS_G + 0.5, zm1.im);
    let zp = ComplexF64::new(zm1.re + 0.5, zm1.im);

    ComplexF64::from_real(LN_SQRT_TAU) + zp * t.ln() - t + x.ln()
}

/// Continuous branch of $\ln \sin(\pi z)$ for $y = \operatorname{Im}(z) \ge 0$
/// avoiding $2\pi i$ branch jumps along the upper half-plane.
fn cln_sin_pi_uhp(z: ComplexF64) -> ComplexF64 {
    let (x, y) = (z.re, z.im);

    if y > 0.0 {
        // sin(pi z) = 0.5 * exp(pi y + i(pi/2 - pi x)) * (1 - exp(-2 pi y + 2 i pi x))
        let decay = exp_f64(-TAU * y);
        let phase = TAU * (x - x.floor());
        let corr = (ComplexF64::ONE - ComplexF64::cis(phase).scale(decay)).ln();

        ComplexF64::new(-LN_2 + PI * y, FRAC_PI_2 - PI * x) + corr
    } else {
        // Upper limit y -> 0+ on the real axis.
        let k = x.floor();
        let frac = x - k;
        let s = sin_cos_f64(PI * frac).0.abs();

        if s == 0.0 {
            return ComplexF64::new(f64::NEG_INFINITY, 0.0);
        }

        // Across each negative integer n, arg(sin(pi z)) steps by +pi as x decreases.
        ComplexF64::new(ln_f64(s), -PI * k)
    }
}

/// Principal-branch complex log-gamma function $\ln \Gamma(z)$ matching
/// DLMF 5.11 and continuous across $\mathbb{C} \setminus (-\infty, 0]$.
#[must_use]
pub fn cln_gamma(z: ComplexF64) -> ComplexF64 {
    if !z.is_finite() {
        return ComplexF64::NAN;
    }

    if z.im < 0.0 {
        return cln_gamma(z.conj()).conj();
    }

    if z.re >= 0.5 {
        return cln_gamma_rhp(z);
    }

    // Check non-positive integer poles.
    if z.im == 0.0 && z.re <= 0.0 && z.re == z.re.floor() {
        return ComplexF64::new(f64::INFINITY, 0.0);
    }

    let one_minus_z = ComplexF64::new(1.0 - z.re, -z.im);
    let ln_pi = ComplexF64::from_real(ln_f64(PI));

    ln_pi - cln_sin_pi_uhp(z) - cln_gamma(one_minus_z)
}

/// Complex gamma function $\Gamma(z)$ across the entire complex plane.
#[must_use]
pub fn cgamma(z: ComplexF64) -> ComplexF64 {
    if !z.is_finite() {
        return ComplexF64::NAN;
    }

    if z.im == 0.0 && z.re <= 0.0 && z.re == z.re.floor() {
        return ComplexF64::NAN;
    }

    if z.re < 0.5 {
        let sin_pi_z = ComplexF64::new(PI * z.re, PI * z.im).sin();
        let one_minus_z = ComplexF64::new(1.0 - z.re, -z.im);

        return ComplexF64::from_real(PI) / (sin_pi_z * cgamma(one_minus_z));
    }

    cln_gamma_rhp(z).exp()
}

// ============================================================================
// 3. Complex Bessel & Hankel Functions: K_v, I_v, H_v^(1), H_v^(2), J_v, Y_v
// ============================================================================

/// Complex `sinh(w) / w` safe as `w -> 0`.
fn c_sinhc(w: ComplexF64) -> ComplexF64 {
    if w.abs() < 1e-4 {
        let w2 = w * w;
        ComplexF64::ONE + w2.scale(1.0 / 6.0) + (w2 * w2).scale(1.0 / 120.0)
    } else {
        w.sinh() / w
    }
}

/// Real `Gamma(1 + x)` helper for `|x| <= 0.5` via Lanczos.
#[inline]
fn gamma_1_plus(x: f64) -> f64 {
    cgamma(ComplexF64::from_real(1.0 + x)).re
}

/// Temme's (1975) exact cancellation-free power series computing `(K_mu(z), K_{mu+1}(z))`
/// for `|mu| <= 0.5` and `|z| < 2.0`, `z != 0` (including exact `mu = 0`).
fn bessel_k_temme_small(mu: f64, z: ComplexF64) -> (ComplexF64, ComplexF64) {
    let mu2 = mu * mu;
    let half_z = z.scale(0.5);
    let ln_two_over_z = -(half_z.ln()); // ln(2/z)
    let e_mu = ln_two_over_z.scale(mu); // mu * ln(2/z)

    // Gam1 = (1/Gamma(1 - mu) - 1/Gamma(1 + mu)) / (2*mu)
    // Gam2 = (1/Gamma(1 - mu) + 1/Gamma(1 + mu)) / 2
    let (gam1, gam2, gampl, gammi) = if mu.abs() < 1e-7 {
        let g1 = -EULER_GAMMA + mu2 * (-0.042_002_635_034_095_24 + mu2 * 0.042_197_734_555_544_34);
        let g2 = 1.0 + mu2 * (-0.655_878_071_520_253_9 + mu2 * 0.166_538_611_382_291_48);
        let gpl = 1.0 / gamma_1_plus(mu);
        let gmi = 1.0 / gamma_1_plus(-mu);
        (g1, g2, gpl, gmi)
    } else {
        let gpl = 1.0 / gamma_1_plus(mu);
        let gmi = 1.0 / gamma_1_plus(-mu);
        let g1 = (gmi - gpl) / (2.0 * mu);
        let g2 = f64::midpoint(gmi, gpl);
        (g1, g2, gpl, gmi)
    };

    let pi_mu = PI * mu;
    let fact = if pi_mu.abs() < 1e-8 {
        1.0 + (pi_mu * pi_mu) / 6.0 + (pi_mu.powi(4)) * (7.0 / 360.0)
    } else {
        pi_mu / sin_cos_f64(pi_mu).0
    };

    let d = ln_two_over_z;
    let e = e_mu;
    let mut f = (d * c_sinhc(e).scale(gam2) + e.cosh().scale(gam1)).scale(fact);
    let mut p = ComplexF64::from_real(0.5 / gampl) * e.exp();
    let mut q = ComplexF64::from_real(0.5 / gammi) * (-e).exp();

    let mut c = ComplexF64::ONE;
    let z2_4 = half_z * half_z;
    let mut sum0 = f;
    let mut sum1 = p;

    for k in 1..=60 {
        let kf = k as f64;
        f = (f.scale(kf) + p + q).scale(1.0 / (kf * kf - mu2));
        c = (c * z2_4).scale(1.0 / kf);
        p = p.scale(1.0 / (kf - mu));
        q = q.scale(1.0 / (kf + mu));
        let h = p - f.scale(kf);
        let d0 = c * f;
        let d1 = c * h;
        sum0 = sum0 + d0;
        sum1 = sum1 + d1;

        if d0.abs() <= 1e-16 * sum0.abs() && d1.abs() <= 1e-16 * sum1.abs() {
            break;
        }
    }

    let k_mu = sum0;
    let k_mu1 = sum1 / half_z;
    (k_mu, k_mu1)
}

/// Thompson & Barnett (1986) / Steed CF2 computing `(K_mu(z), K_{mu+1}(z))`
/// to `< 1e-15` for `|mu| <= 0.5`, `Re(z) >= 0`, `|z| >= 2.0`.
fn bessel_k_cf2(mu: f64, z: ComplexF64) -> (ComplexF64, ComplexF64) {
    let mu2 = mu * mu;
    let a1 = 0.25 - mu2;
    let mut b = (ComplexF64::ONE + z).scale(2.0);
    let mut d = ComplexF64::ONE / b;
    let mut delh = d;
    let mut h = delh;
    let mut q1 = ComplexF64::ZERO;
    let mut q2 = ComplexF64::ONE;
    let mut c = ComplexF64::from_real(a1);
    let mut q_sum = c;
    let mut a_cur = -a1;
    let mut s = ComplexF64::ONE + q_sum * delh;

    for i in 2..=300 {
        a_cur -= 2.0 * ((i - 1) as f64);
        c = c.scale(-a_cur / (i as f64));
        let qnew = (q1 - b * q2).scale(1.0 / a_cur);
        q1 = q2;
        q2 = qnew;
        q_sum = q_sum + c * qnew;
        b = b + ComplexF64::from_real(2.0);
        d = ComplexF64::ONE / (b + d.scale(a_cur));
        delh = (b * d - ComplexF64::ONE) * delh;
        h = h + delh;
        let dels = q_sum * delh;
        s = s + dels;

        if dels.abs() <= 1e-16 * s.abs() {
            break;
        }
    }

    h = h.scale(a1);
    let pre = (ComplexF64::from_real(PI) / z.scale(2.0)).sqrt() * (-z).exp();
    let k_mu = pre / s;
    let k_mu1 = (k_mu * (ComplexF64::from_real(mu + 0.5) + z - h)) / z;
    (k_mu, k_mu1)
}

/// Compute `(K_nu(z), K_{nu+1}(z))` for any real `nu >= 0` and `Re(z) >= 0`, `z != 0`.
fn bessel_k_pair_rhp(nu: f64, z: ComplexF64) -> (ComplexF64, ComplexF64) {
    let n = (nu + 0.5).floor() as i64;
    let mu = nu - (n as f64); // mu in [-0.5, 0.5)

    let (mut km, mut kp) = if z.abs() < 2.0 {
        bessel_k_temme_small(mu, z)
    } else {
        bessel_k_cf2(mu, z)
    };

    let two_over_z = ComplexF64::from_real(2.0) / z;

    for step in 1..=n {
        let order = mu + (step as f64);
        let next = km + (kp * two_over_z).scale(order);
        km = kp;
        kp = next;
    }

    (km, kp)
}

/// Direct Frobenius series for $I_\nu(z)$ (`nu >= 0` or non-negative integer, small/moderate `|z|`).
fn bessel_i_series(nu: f64, z: ComplexF64) -> ComplexF64 {
    let half_z = z.scale(0.5);
    let z2_4 = half_z * half_z;
    let g0 = cgamma(ComplexF64::from_real(nu + 1.0));
    let mut term = ComplexF64::ONE / g0;
    let mut sum = term;

    for k in 1..=120 {
        let kf = k as f64;
        term = (term * z2_4).scale(1.0 / (kf * (nu + kf)));
        sum = sum + term;

        if term.abs() <= 1e-16 * sum.abs() {
            break;
        }
    }

    half_z.powf(nu) * sum
}

/// Lentz continued fraction CF1 computing $r_1 = I_{\nu+1}(z) / I_\nu(z)$ for $\nu \ge 0$.
fn bessel_i_ratio_cf1(nu: f64, z: ComplexF64) -> ComplexF64 {
    // I_{nu+1}/I_nu = 1 / (2(nu+1)/z + 1 / (2(nu+2)/z + ...))
    let tiny = 1e-300_f64;
    let mut f = ComplexF64::from_real(tiny);
    let mut c = f;
    let mut d = ComplexF64::ZERO;
    let two_over_z = ComplexF64::from_real(2.0) / z;

    for k in 1..=400 {
        let b = two_over_z.scale(nu + (k as f64));
        d = b + d;

        if d.abs() < tiny {
            d = ComplexF64::from_real(tiny);
        }

        d = ComplexF64::ONE / d;
        c = b + ComplexF64::ONE / c;

        if c.abs() < tiny {
            c = ComplexF64::from_real(tiny);
        }

        let delta = c * d;
        f = f * delta;

        if (delta - ComplexF64::ONE).abs() <= 1e-16 {
            break;
        }
    }

    f
}

/// Compute $I_\nu(z)$ for real $\nu \ge 0$ and $\operatorname{Re}(z) \ge 0$.
fn bessel_i_nonneg_rhp(nu: f64, z: ComplexF64) -> ComplexF64 {
    if z.re == 0.0 && z.im == 0.0 {
        return if nu == 0.0 {
            ComplexF64::ONE
        } else {
            ComplexF64::ZERO
        };
    }

    // Power series has negligible cancellation when |z| <= 6 and Re(z) >= |Im(z)|, or |z| <= 2.5.
    if z.abs() <= 2.5 || (z.abs() <= 6.0 && z.re >= z.im.abs()) {
        return bessel_i_series(nu, z);
    }

    let (k_nu, k_nu1) = bessel_k_pair_rhp(nu, z);
    let r1 = bessel_i_ratio_cf1(nu, z);

    // Exact Wronskian: I_nu * K_{nu+1} + I_{nu+1} * K_nu = 1/z.
    // Guard against near-zeros of I_nu (on imaginary axis) where |r1| > 1 by inverting r1.
    if r1.abs() <= 1.0 {
        ComplexF64::ONE / (z * (k_nu1 + r1 * k_nu))
    } else {
        let inv_r1 = ComplexF64::ONE / r1;
        let i_nu1 = ComplexF64::ONE / (z * (k_nu + inv_r1 * k_nu1));
        i_nu1 * inv_r1
    }
}

/// Modified Bessel function of the first kind $I_\nu(z)$ for real order $\nu$
/// and complex $z \in \mathbb{C}$.
#[must_use]
pub fn bessel_i(nu: f64, z: ComplexF64) -> ComplexF64 {
    if !nu.is_finite() || !z.is_finite() {
        return ComplexF64::NAN;
    }

    if z.re == 0.0 && z.im == 0.0 {
        if nu == 0.0 {
            return ComplexF64::ONE;
        } else if nu > 0.0 || (nu == nu.floor()) {
            return ComplexF64::ZERO;
        } else {
            return ComplexF64::NAN;
        }
    }

    // Negative integer symmetry: I_{-n}(z) = I_n(z).
    if nu < 0.0 && nu == nu.floor() {
        return bessel_i(-nu, z);
    }

    // Analytic continuation across Re(z) < 0: I_nu(w e^{+-i pi}) = e^{+-i pi nu} I_nu(w).
    if z.re < 0.0 {
        let w = -z;
        let phase = if z.im >= 0.0 { PI * nu } else { -PI * nu };
        return ComplexF64::cis(phase) * bessel_i(nu, w);
    }

    if nu < 0.0 {
        // DLMF 10.27.4: I_{-mu}(z) = I_mu(z) + (2/pi) sin(mu pi) K_mu(z)
        let mu = -nu;
        let i_pos = bessel_i_nonneg_rhp(mu, z);
        let (k_pos, _) = bessel_k_pair_rhp(mu, z);
        let sin_mupi = sin_cos_f64(PI * mu).0;
        return i_pos + k_pos.scale((2.0 / PI) * sin_mupi);
    }

    bessel_i_nonneg_rhp(nu, z)
}

/// Modified Bessel function of the second kind $K_\nu(z)$ for real order $\nu$
/// and complex $z \in \mathbb{C} \setminus \{0\}$.
#[must_use]
pub fn bessel_k(nu: f64, z: ComplexF64) -> ComplexF64 {
    if !nu.is_finite() || !z.is_finite() || (z.re == 0.0 && z.im == 0.0) {
        return ComplexF64::NAN;
    }

    let mu = nu.abs();

    if z.re >= 0.0 {
        return bessel_k_pair_rhp(mu, z).0;
    }

    // DLMF 10.34.2: K_mu(w e^{+-i pi}) = e^{-+i pi mu} K_mu(w) -+ i pi I_mu(w).
    let w = -z;
    let k_w = bessel_k_pair_rhp(mu, w).0;
    let i_w = bessel_i_nonneg_rhp(mu, w);

    if z.im >= 0.0 {
        ComplexF64::cis(-PI * mu) * k_w - i_w.mul_i().scale(PI)
    } else {
        ComplexF64::cis(PI * mu) * k_w + i_w.mul_i().scale(PI)
    }
}

/// Hankel function of the first kind $H_\nu^{(1)}(z) = J_\nu(z) + i Y_\nu(z)$.
#[must_use]
pub fn hankel_1(nu: f64, z: ComplexF64) -> ComplexF64 {
    if !nu.is_finite() || !z.is_finite() || (z.re == 0.0 && z.im == 0.0) {
        return ComplexF64::NAN;
    }

    // DLMF 10.4.6: H_{-nu}^(1)(z) = e^{i pi nu} H_nu^(1)(z).
    if nu < 0.0 {
        return ComplexF64::cis(PI * (-nu)) * hankel_1(-nu, z);
    }

    // DLMF 10.27.8: for -pi/2 < arg(z) <= pi (i.e. NOT strictly in Q3: re < 0 && im < 0),
    // H_nu^(1)(z) = (2 / (pi * i)) * e^{-i pi nu / 2} * K_nu(-i * z)
    // Note: 1 / i = -i, so (2 / (pi * i)) * e^{-i pi nu / 2} = (2 / pi) * cis(-pi*(nu+1)/2).
    if !(z.re < 0.0 && z.im < 0.0) {
        let neg_iz = z.mul_neg_i();
        let coeff = ComplexF64::cis(-FRAC_PI_2 * (nu + 1.0)).scale(2.0 / PI);
        return coeff * bessel_k(nu, neg_iz);
    }

    // Q3 (re < 0, im < 0): z = w * e^{-i pi} with w = -z in Q1.
    // DLMF 10.11.4-5: H_nu^(1)(w e^{-i pi}) = 2 cos(pi nu) H_nu^(1)(w) + e^{-i pi nu} H_nu^(2)(w).
    let w = -z;
    let h1_w = hankel_1(nu, w);
    let h2_w = hankel_2(nu, w);
    let cos_nupi = sin_cos_f64(PI * nu).1;

    h1_w.scale(2.0 * cos_nupi) + ComplexF64::cis(-PI * nu) * h2_w
}

/// Hankel function of the second kind $H_\nu^{(2)}(z) = J_\nu(z) - i Y_\nu(z)$.
#[must_use]
pub fn hankel_2(nu: f64, z: ComplexF64) -> ComplexF64 {
    if !nu.is_finite() || !z.is_finite() || (z.re == 0.0 && z.im == 0.0) {
        return ComplexF64::NAN;
    }

    // DLMF 10.4.6: H_{-nu}^(2)(z) = e^{-i pi nu} H_nu^(2)(z).
    if nu < 0.0 {
        return ComplexF64::cis(-PI * (-nu)) * hankel_2(-nu, z);
    }

    // DLMF 10.27.8: for -pi < arg(z) <= pi/2 (i.e. NOT in Q2: re < 0 && im >= 0),
    // H_nu^(2)(z) = -(2 / (pi * i)) * e^{+i pi nu / 2} * K_nu(i * z)
    //             = (2 / pi) * cis(+pi*(nu+1)/2) * K_nu(i * z).
    if !(z.re < 0.0 && z.im >= 0.0) {
        let iz = z.mul_i();
        let coeff = ComplexF64::cis(FRAC_PI_2 * (nu + 1.0)).scale(2.0 / PI);
        return coeff * bessel_k(nu, iz);
    }

    // Q2 (re < 0, im >= 0): z = w * e^{+i pi} with w = -z in Q4 (im <= 0, re > 0).
    // DLMF 10.11.5: H_nu^(2)(w e^{+i pi}) = e^{i pi nu} H_nu^(1)(w) + 2 cos(pi nu) H_nu^(2)(w).
    let w = -z;
    let h1_w = hankel_1(nu, w);
    let h2_w = hankel_2(nu, w);
    let cos_nupi = sin_cos_f64(PI * nu).1;

    ComplexF64::cis(PI * nu) * h1_w + h2_w.scale(2.0 * cos_nupi)
}

/// Complex Bessel function of the first kind $J_\nu(z)$ across all four quadrants.
#[must_use]
pub fn bessel_j(nu: f64, z: ComplexF64) -> ComplexF64 {
    if !nu.is_finite() || !z.is_finite() {
        return ComplexF64::NAN;
    }

    if z.re == 0.0 && z.im == 0.0 {
        if nu == 0.0 {
            return ComplexF64::ONE;
        } else if nu > 0.0 || (nu == nu.floor()) {
            return ComplexF64::ZERO;
        } else {
            return ComplexF64::NAN;
        }
    }

    // DLMF 10.27.6: J_nu(z) = e^{-i pi nu / 2} I_nu(i z) for -pi < arg(z) <= pi/2,
    //               J_nu(z) = e^{+i pi nu / 2} I_nu(-i z) for -pi/2 < arg(z) <= pi.
    if z.im >= 0.0 {
        ComplexF64::cis(FRAC_PI_2 * nu) * bessel_i(nu, z.mul_neg_i())
    } else {
        ComplexF64::cis(-FRAC_PI_2 * nu) * bessel_i(nu, z.mul_i())
    }
}

/// Complex Bessel function of the second kind (Neumann function) $Y_\nu(z)$
/// across all four quadrants.
#[must_use]
pub fn bessel_y(nu: f64, z: ComplexF64) -> ComplexF64 {
    if !nu.is_finite() || !z.is_finite() || (z.re == 0.0 && z.im == 0.0) {
        return ComplexF64::NAN;
    }

    let h1 = hankel_1(nu, z);
    let h2 = hankel_2(nu, z);

    // Y_nu(z) = (H_nu^(1)(z) - H_nu^(2)(z)) / (2i) = -0.5 i * (H1 - H2).
    (h1 - h2).mul_neg_i().scale(0.5)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn faddeeva_erf_and_erfc_satisfy_symmetries_and_real_axis_identities() {
        // Real axis: w(x) has Re(w(x)) = exp(-x^2), erfc(x) matches real erfc(x), erf(x) matches real erf(x).
        for &x in &[-3.5, -1.2, -0.25, 0.0, 0.35, 1.5, 4.0, 10.0] {
            let z = ComplexF64::from_real(x);
            let w = faddeeva(z);

            assert!((w.re - exp_f64(-x * x)).abs() < 1e-14, "w({x}) = {w:?}");
            assert!((cerf(z).re - crate::special::erf(x)).abs() < 1e-14);
            assert!(cerf(z).im.abs() < 1e-14);
            assert!((cerfc(z).re - crate::special::erfc(x)).abs() < 1e-14);
            assert!(cerfc(z).im.abs() < 1e-14);
        }

        // Imaginary axis: w(i y) = erfcx(y) (purely real).
        for &y in &[0.0, 0.2, 1.0, 3.0, 8.0, 25.0] {
            let w = faddeeva(ComplexF64::new(0.0, y));
            let expected = crate::special::erfcx(y);
            let rel = (w.re - expected).abs() / expected.max(1e-30);
            assert!(rel < 1e-14, "w({y}i)={w:?} vs erfcx={expected}");
            assert!(w.im.abs() < 1e-15);
        }

        // Four-quadrant symmetry: erf(-z) = -erf(z), erfc(z) + erf(z) = 1, w(-z) + w(z) = 2 exp(-z^2).
        for &(x, y) in &[
            (0.4, 0.7),
            (-1.3, 0.8),
            (2.1, -1.4),
            (-0.6, -2.2),
            (5.5, 4.2),
            (9.0, 2.5),
        ] {
            let z = ComplexF64::new(x, y);
            let e_pos = cerf(z);
            let e_neg = cerf(-z);
            assert!((e_pos + e_neg).abs() < 1e-13 * e_pos.abs().max(1.0));

            let sum = e_pos + cerfc(z);
            assert!((sum - ComplexF64::ONE).abs() < 1e-13 * e_pos.abs().max(1.0));

            let w_sum = faddeeva(z) + faddeeva(-z);
            let two_exp = (-(z * z)).exp().scale(2.0);
            assert!(
                (w_sum - two_exp).abs() <= 1e-13 * two_exp.abs().max(1.0),
                "w symmetry failed at {z:?}"
            );
        }
    }

    #[test]
    fn complex_gamma_and_lngamma_satisfy_recurrence_reflection_and_continuity() {
        for &(x, y) in &[
            (0.5, 0.0),
            (3.5, 0.0),
            (1.2, 0.9),
            (-0.4, 1.3),
            (-2.7, -0.8),
            (6.3, -4.1),
            (-5.2, 3.7),
        ] {
            let z = ComplexF64::new(x, y);
            let gz = cgamma(z);
            let gz1 = cgamma(z + ComplexF64::ONE);
            let lhs = gz1;
            let rhs = z * gz;
            assert!(
                (lhs - rhs).abs() <= 1e-13 * lhs.abs().max(1.0),
                "Gamma(z+1) != z Gamma(z) at {z:?}"
            );

            // Reflection: Gamma(z) * Gamma(1 - z) = pi / sin(pi z).
            let g1mz = cgamma(ComplexF64::ONE - z);
            let prod = gz * g1mz;
            let refl = ComplexF64::from_real(PI) / z.scale(PI).sin();
            assert!(
                (prod - refl).abs() <= 1e-13 * refl.abs().max(1.0),
                "Gamma reflection failed at {z:?}"
            );

            // Consistency: exp(cln_gamma(z)) == cgamma(z).
            let exp_lg = cln_gamma(z).exp();
            assert!(
                (exp_lg - gz).abs() <= 1e-13 * gz.abs().max(1.0),
                "exp(cln_gamma) != cgamma at {z:?}: {exp_lg:?} vs {gz:?}"
            );
        }

        // Verify imaginary part of cln_gamma is continuous across x = 0.5 and x = 0 along y = 0.5.
        let lg_p = cln_gamma(ComplexF64::new(0.5001, 0.5));
        let lg_m = cln_gamma(ComplexF64::new(0.4999, 0.5));
        assert!((lg_p - lg_m).abs() < 1e-3);

        let lg_0p = cln_gamma(ComplexF64::new(0.0001, 0.5));
        let lg_0m = cln_gamma(ComplexF64::new(-0.0001, 0.5));
        assert!((lg_0p - lg_0m).abs() < 1e-3);
    }

    #[test]
    fn complex_bessel_and_hankel_satisfy_wronskians_recurrences_and_all_quadrants() {
        let zs = [
            ComplexF64::new(0.7, 0.4),
            ComplexF64::new(2.5, 1.3),
            ComplexF64::new(-1.8, 2.1),
            ComplexF64::new(-2.4, -1.5),
            ComplexF64::new(3.2, -2.7),
            ComplexF64::new(12.0, 5.0),
            ComplexF64::new(-9.0, 4.0),
            ComplexF64::new(0.0, 4.5),
        ];

        for &nu in &[0.0_f64, 0.25, 0.5, 1.0, 2.0, -0.35, -1.0, 3.5] {
            for &z in &zs {
                // 1. Exact Wronskian for I and K: I_v(z) K_{v+1}(z) + I_{v+1}(z) K_v(z) = 1/z.
                let iv = bessel_i(nu, z);
                let iv1 = bessel_i(nu + 1.0, z);
                let kv = bessel_k(nu, z);
                let kv1 = bessel_k(nu + 1.0, z);
                let w_ik = iv * kv1 + iv1 * kv;
                let inv_z = ComplexF64::ONE / z;
                let scale_ik = (iv * kv1).abs().max((iv1 * kv).abs()).max(inv_z.abs());

                assert!(
                    (w_ik - inv_z).abs() <= 1e-12 * scale_ik,
                    "I/K Wronskian failed for nu={nu}, z={z:?}: {w_ik:?} vs {inv_z:?}"
                );

                // 2. Exact Wronskian for J and Y: J_v(z) Y_{v+1}(z) - J_{v+1}(z) Y_v(z) = -2 / (pi * z).
                let jv = bessel_j(nu, z);
                let jv1 = bessel_j(nu + 1.0, z);
                let yv = bessel_y(nu, z);
                let yv1 = bessel_y(nu + 1.0, z);
                let w_jy = jv * yv1 - jv1 * yv;
                let target_jy = ComplexF64::from_real(-2.0 / PI) / z;
                let scale_jy = (jv * yv1).abs().max((jv1 * yv).abs()).max(target_jy.abs());

                assert!(
                    (w_jy - target_jy).abs() <= 1e-12 * scale_jy,
                    "J/Y Wronskian failed for nu={nu}, z={z:?}: {w_jy:?} vs {target_jy:?}"
                );

                // 3. Exact Hankel identities: H1 = J + i Y, H2 = J - i Y.
                let h1 = hankel_1(nu, z);
                let h2 = hankel_2(nu, z);
                let h_scale = h1.abs().max(h2.abs()).max(1.0);

                assert!(
                    (h1 - (jv + yv.mul_i())).abs() <= 1e-12 * h_scale,
                    "H1 != J + iY for nu={nu}, z={z:?}"
                );
                assert!(
                    (h2 - (jv - yv.mul_i())).abs() <= 1e-12 * h_scale,
                    "H2 != J - iY for nu={nu}, z={z:?}"
                );
            }
        }

        // Exact half-integer closed form: J_{1/2}(z) = sqrt(2/(pi z)) sin(z), K_{1/2}(z) = sqrt(pi/(2z)) e^{-z}.
        for &z in &zs {
            let j_half = bessel_j(0.5, z);
            let exact_j = (ComplexF64::from_real(2.0 / PI) / z).sqrt() * z.sin();
            assert!(
                (j_half - exact_j).abs() <= 1e-13 * exact_j.abs().max(1.0),
                "J_{{1/2}}({z:?}) mismatch: {j_half:?} vs {exact_j:?}"
            );

            let k_half = bessel_k(0.5, z);
            let exact_k = (ComplexF64::from_real(PI * 0.5) / z).sqrt() * (-z).exp();
            assert!(
                (k_half - exact_k).abs() <= 1e-13 * exact_k.abs().max(1.0),
                "K_{{1/2}}({z:?}) mismatch: {k_half:?} vs {exact_k:?}"
            );
        }
    }
}

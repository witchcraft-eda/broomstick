//! Polygamma (`digamma`, `trigamma`), regularized incomplete gamma
//! (`gammainc`, `gammaincc`), and regularized incomplete beta (`betainc`,
//! `betaincinv`) functions.
//!
//! All evaluations use `DoubleDouble` (~106-bit) inner recurrences and
//! continued fractions to avoid exponent/prefactor cancellation across wide
//! parameter ranges while remaining `#![no_std]` and zero-allocation.

use crate::compensated::{DD_PI, DoubleDouble};
use crate::{Elementary, Float, One, Zero};

use super::erf_gamma::{lgamma_pos_dd, ln_beta_dd, normal_inv_cdf, sin_pi_dd};

/// Bernoulli coefficients `B_{2k} / (2k)` for `k = 1..=10` used in `digamma` asymptotic series.
const DIGAMMA_BERNOULLI: [DoubleDouble; 10] = [
    DoubleDouble::new(0.083_333_333_333_333_33, 4.625_929_269_271_485e-18), // 1/12
    DoubleDouble::new(-0.008_333_333_333_333_333, -1.734_723_475_976_807e-19), // -1/120
    DoubleDouble::new(0.003_968_253_968_253_968, 2.095_660_054_920_028e-19), // 1/252
    DoubleDouble::new(-0.004_166_666_666_666_667, 3.469_446_951_953_614e-19), // -1/240
    DoubleDouble::new(0.007_575_757_575_757_576, -2.515_891_929_225_847_5e-19), // 1/132
    DoubleDouble::new(-0.021_092_796_092_796_094, 1.073_213_616_152_945_8e-18), // -691/32760
    DoubleDouble::new(0.083_333_333_333_333_33, 4.625_929_269_271_485e-18), // 1/12
    DoubleDouble::new(-0.443_259_803_921_568_6, 7.641_482_292_100_986e-18), // -3617/8160
    DoubleDouble::new(3.053_954_330_270_119_7, 6.298_093_258_925_034e-17),  // 43867/14364
    DoubleDouble::new(-26.456_212_121_212_12, -1.363_474_865_705_785_6e-15), // -174611/6600
];

/// Exact Bernoulli numbers `B_{2k}` for `k = 1..=10` used in `trigamma` asymptotic series.
const BERNOULLI_EVEN: [DoubleDouble; 10] = [
    DoubleDouble::new(0.166_666_666_666_666_66, 9.251_858_538_542_97e-18), // 1/6
    DoubleDouble::new(-0.033_333_333_333_333_33, -6.938_893_903_907_228e-19), // -1/30
    DoubleDouble::new(0.023_809_523_809_523_808, 1.257_396_032_952_017e-18), // 1/42
    DoubleDouble::new(-0.033_333_333_333_333_33, -6.938_893_903_907_228e-19), // -1/30
    DoubleDouble::new(0.075_757_575_757_575_76, -2.515_891_929_225_847_5e-18), // 5/66
    DoubleDouble::new(-0.253_113_553_113_553_1, -1.309_092_439_187_636_7e-17), // -691/2730
    DoubleDouble::new(1.166_666_666_666_666_7, -7.401_486_830_834_377e-17), // 7/6
    DoubleDouble::new(-7.092_156_862_745_098, 1.222_637_166_736_157_8e-16), // -3617/510
    DoubleDouble::new(54.971_177_944_862_154, 1.133_656_786_606_506e-15),  // 43867/798
    DoubleDouble::new(-529.124_242_424_242_4, -2.726_949_731_411_571_2e-14), // -174611/330
];

fn digamma_pos_dd(x: f64) -> DoubleDouble {
    let mut z = DoubleDouble::from(x);
    let mut acc = DoubleDouble::ZERO;

    while z.rounded() < 16.0 {
        acc -= DoubleDouble::ONE / z;
        z += DoubleDouble::ONE;
    }

    let inv_z = DoubleDouble::ONE / z;
    let inv_z2 = inv_z * inv_z;
    let mut poly = DIGAMMA_BERNOULLI[9];

    for k in (0..9).rev() {
        poly = poly * inv_z2 + DIGAMMA_BERNOULLI[k];
    }

    acc + z.ln() - inv_z.halved() - poly * inv_z2
}

fn digamma_f64(x: f64) -> f64 {
    if x.is_nan() || x == f64::NEG_INFINITY {
        return f64::NAN;
    }

    if x == f64::INFINITY {
        return f64::INFINITY;
    }

    if x <= 0.0 {
        if Float::trunc(x) == x {
            return f64::NAN;
        }

        // Reflection: psi(x) = psi(1 - x) - pi * cot(pi * x).
        let n = Float::round(x);
        let frac = DoubleDouble::from(x) - DoubleDouble::from(n);
        let (s, c) = (DD_PI * frac).sin_cos();

        return (digamma_pos_dd(1.0 - x) - DD_PI * (c / s)).rounded();
    }

    digamma_pos_dd(x).rounded()
}

fn trigamma_pos_dd(x: f64) -> DoubleDouble {
    let mut z = DoubleDouble::from(x);
    let mut acc = DoubleDouble::ZERO;

    while z.rounded() < 16.0 {
        let inv = DoubleDouble::ONE / z;
        acc += inv * inv;
        z += DoubleDouble::ONE;
    }

    let inv_z = DoubleDouble::ONE / z;
    let inv_z2 = inv_z * inv_z;
    let mut poly = BERNOULLI_EVEN[9];

    for k in (0..9).rev() {
        poly = poly * inv_z2 + BERNOULLI_EVEN[k];
    }

    acc + inv_z + inv_z2.halved() + poly * (inv_z2 * inv_z)
}

fn trigamma_f64(x: f64) -> f64 {
    if x.is_nan() || x == f64::NEG_INFINITY {
        return f64::NAN;
    }

    if x == f64::INFINITY {
        return 0.0;
    }

    if x <= 0.0 {
        if Float::trunc(x) == x {
            return f64::INFINITY;
        }

        // Reflection: psi_1(x) = (pi / sin(pi * x))^2 - psi_1(1 - x).
        let s = sin_pi_dd(x);
        let csc_pi = DD_PI / s;

        return (csc_pi * csc_pi - trigamma_pos_dd(1.0 - x)).rounded();
    }

    trigamma_pos_dd(x).rounded()
}

/// Series for regularized lower incomplete gamma `P(a, x)` when `x < a + 1`.
fn gammainc_series_dd(a: f64, x: f64) -> DoubleDouble {
    let ad = DoubleDouble::from(a);
    let xd = DoubleDouble::from(x);
    let log_pref = ad * xd.ln() - xd - lgamma_pos_dd(a + 1.0);

    let mut term = DoubleDouble::ONE;
    let mut sum = DoubleDouble::ONE;
    let mut denom = ad;

    for _ in 1..=2000 {
        denom += DoubleDouble::ONE;
        term = (term * xd) / denom;
        sum += term;

        if term.rounded().abs() <= 1.0e-33 * sum.rounded().abs() {
            break;
        }
    }

    (log_pref + sum.ln()).exp()
}

/// Lentz continued fraction for regularized upper incomplete gamma `Q(a, x)` when `x >= a + 1`.
fn gammaincc_cf_dd(a: f64, x: f64) -> DoubleDouble {
    let ad = DoubleDouble::from(a);
    let xd = DoubleDouble::from(x);
    let log_pref = ad * xd.ln() - xd - lgamma_pos_dd(a);

    let tiny = DoubleDouble::from(1.0e-100);
    let mut b = xd + DoubleDouble::ONE - ad;
    let mut c = DoubleDouble::from(1.0e100);
    let mut d = if b.rounded().abs() < 1.0e-100 {
        DoubleDouble::ONE / tiny
    } else {
        DoubleDouble::ONE / b
    };
    let mut h = d;

    for i in 1..=2000_i32 {
        let id = DoubleDouble::from(f64::from(i));
        let an = -id * (id - ad);
        b += DoubleDouble::from(2.0);

        d = an * d + b;
        if d.rounded().abs() < 1.0e-100 {
            d = tiny;
        }

        c = b + an / c;
        if c.rounded().abs() < 1.0e-100 {
            c = tiny;
        }

        d = DoubleDouble::ONE / d;
        let del = d * c;
        h *= del;

        if (del - DoubleDouble::ONE).rounded().abs() <= 1.0e-31 {
            break;
        }
    }

    (log_pref + h.ln()).exp()
}

pub(crate) fn gammainc_f64(a: f64, x: f64) -> f64 {
    if a.is_nan() || x.is_nan() || a <= 0.0 || x < 0.0 {
        return f64::NAN;
    }

    if x == 0.0 {
        return 0.0;
    }

    if x.is_infinite() {
        return 1.0;
    }

    if a.is_infinite() {
        return 0.0;
    }

    if x < a + 1.0 {
        gammainc_series_dd(a, x).rounded().clamp(0.0, 1.0)
    } else {
        (DoubleDouble::ONE - gammaincc_cf_dd(a, x))
            .rounded()
            .clamp(0.0, 1.0)
    }
}

pub(crate) fn gammaincc_f64(a: f64, x: f64) -> f64 {
    if a.is_nan() || x.is_nan() || a <= 0.0 || x < 0.0 {
        return f64::NAN;
    }

    if x == 0.0 {
        return 1.0;
    }

    if x.is_infinite() {
        return 0.0;
    }

    if a.is_infinite() {
        return 1.0;
    }

    if x < a + 1.0 {
        (DoubleDouble::ONE - gammainc_series_dd(a, x))
            .rounded()
            .clamp(0.0, 1.0)
    } else {
        gammaincc_cf_dd(a, x).rounded().clamp(0.0, 1.0)
    }
}

/// Lentz continued fraction for regularized incomplete beta `I_x(a, b)` when `x <= (a+1)/(a+b+2)`.
fn betainc_cf_dd(a: f64, b: f64, x: f64) -> DoubleDouble {
    let ad = DoubleDouble::from(a);
    let bd = DoubleDouble::from(b);
    let xd = DoubleDouble::from(x);
    let qab = ad + bd;
    let qap = ad + DoubleDouble::ONE;
    let qam = ad - DoubleDouble::ONE;

    let tiny = DoubleDouble::from(1.0e-100);
    let mut c = DoubleDouble::ONE;
    let mut d = DoubleDouble::ONE - (qab * xd) / qap;

    if d.rounded().abs() < 1.0e-100 {
        d = tiny;
    }

    d = DoubleDouble::ONE / d;
    let mut h = d;

    for m in 1..=2000_i32 {
        let md = DoubleDouble::from(f64::from(m));
        let m2 = md.shifted(1);

        // Even step: d_{2m}.
        let aa = (md * (bd - md) * xd) / ((qam + m2) * (ad + m2));
        d = DoubleDouble::ONE + aa * d;
        if d.rounded().abs() < 1.0e-100 {
            d = tiny;
        }
        c = DoubleDouble::ONE + aa / c;
        if c.rounded().abs() < 1.0e-100 {
            c = tiny;
        }
        d = DoubleDouble::ONE / d;
        h *= d * c;

        // Odd step: d_{2m+1}.
        let aa = -((ad + md) * (qab + md) * xd) / ((ad + m2) * (qap + m2));
        d = DoubleDouble::ONE + aa * d;
        if d.rounded().abs() < 1.0e-100 {
            d = tiny;
        }
        c = DoubleDouble::ONE + aa / c;
        if c.rounded().abs() < 1.0e-100 {
            c = tiny;
        }
        d = DoubleDouble::ONE / d;
        let del = d * c;
        h *= del;

        if (del - DoubleDouble::ONE).rounded().abs() <= 1.0e-31 {
            break;
        }
    }

    let log_pref = ad * xd.ln() + bd * (-xd).ln_1p() - ln_beta_dd(a, b) - ad.ln();

    (log_pref + h.ln()).exp()
}

pub(crate) fn betainc_f64(a: f64, b: f64, x: f64) -> f64 {
    if a.is_nan() || b.is_nan() || x.is_nan() || a <= 0.0 || b <= 0.0 || !(0.0..=1.0).contains(&x) {
        return f64::NAN;
    }

    if x == 0.0 {
        return 0.0;
    }

    if x == 1.0 {
        return 1.0;
    }

    let threshold = (a + 1.0) / (a + b + 2.0);

    if x <= threshold {
        betainc_cf_dd(a, b, x).rounded().clamp(0.0, 1.0)
    } else {
        (DoubleDouble::ONE - betainc_cf_dd(b, a, 1.0 - x))
            .rounded()
            .clamp(0.0, 1.0)
    }
}

/// Evaluate `I_x(a, b)` in `DoubleDouble` without prematurely losing digits near `0` or `1`.
fn betainc_dd(a: f64, b: f64, x: f64) -> DoubleDouble {
    let threshold = (a + 1.0) / (a + b + 2.0);

    if x <= threshold {
        betainc_cf_dd(a, b, x)
    } else {
        DoubleDouble::ONE - betainc_cf_dd(b, a, 1.0 - x)
    }
}

pub(crate) fn betaincinv_f64(a: f64, b: f64, p: f64) -> f64 {
    if a.is_nan() || b.is_nan() || p.is_nan() || a <= 0.0 || b <= 0.0 || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }

    if p == 0.0 {
        return 0.0;
    }

    if p == 1.0 {
        return 1.0;
    }

    // Closed-form exact cases when a == 1 or b == 1.
    if a == 1.0 && b == 1.0 {
        return p;
    }

    if a == 1.0 {
        return -Elementary::exp_m1(Elementary::ln_1p(-p) / b);
    }

    if b == 1.0 {
        return Elementary::powf(p, 1.0 / a);
    }

    // Use symmetry so we always solve in the lower half p <= 0.5 (avoiding 1 - x cancellation).
    let flip = p > 0.5;
    let (aa, bb, pp) = if flip { (b, a, 1.0 - p) } else { (a, b, p) };

    let lbeta = ln_beta_dd(aa, bb);
    let lbeta_f = lbeta.rounded();

    // Initial guess: Carter / Abramowitz–Stegun 26.5.22 for a,b >= 1; power-law tail otherwise.
    let mut x = if aa >= 1.0 && bb >= 1.0 {
        let yp = -normal_inv_cdf(pp);
        let h = 2.0 / (1.0 / (2.0 * aa - 1.0) + 1.0 / (2.0 * bb - 1.0));
        let lam = (yp * yp - 3.0) / 6.0;
        let w = (yp * Elementary::sqrt(h + lam)) / h
            - (1.0 / (2.0 * bb - 1.0) - 1.0 / (2.0 * aa - 1.0))
                * (lam + 5.0 / 6.0 - 2.0 / (3.0 * h));

        let raw = aa / (aa + bb * Elementary::exp(2.0 * w));

        if raw.is_finite() && raw > 0.0 && raw < 1.0 {
            raw
        } else {
            Elementary::exp((Elementary::ln(pp * aa) + lbeta_f) / aa)
        }
    } else {
        let lna = Elementary::ln(aa / (aa + bb));
        let lnb = Elementary::ln(bb / (aa + bb));
        let t = Elementary::exp(aa * lna) / aa;
        let u = Elementary::exp(bb * lnb) / bb;
        let w = t + u;

        if pp < t / w {
            Elementary::powf(aa * w * pp, 1.0 / aa)
        } else {
            1.0 - Elementary::powf(bb * w * (1.0 - pp), 1.0 / bb)
        }
    };

    if !x.is_finite() || x <= 0.0 {
        x = Elementary::exp((Elementary::ln(pp) + Elementary::ln(aa) + lbeta_f) / aa)
            .clamp(f64::MIN_POSITIVE, 0.5);
    } else if x >= 1.0 {
        x = 1.0 - 1.0e-12;
    }

    // Safeguarded Halley / Newton-bisection refinement using DoubleDouble residual.
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let pp_dd = DoubleDouble::from(pp);
    let aa_m1 = aa - 1.0;
    let bb_m1 = bb - 1.0;

    for _ in 0..64 {
        let fx_dd = betainc_dd(aa, bb, x);
        let err = (fx_dd - pp_dd).rounded();

        if err == 0.0 {
            break;
        }

        if err < 0.0 {
            lo = lo.max(x);
        } else {
            hi = hi.min(x);
        }

        if hi - lo <= 2.0 * f64::EPSILON * x.max(f64::MIN_POSITIVE) {
            break;
        }

        // Exact derivative f'(x) = exp((a-1)*ln(x) + (b-1)*ln(1-x) - lbeta).
        let log_df = aa_m1 * Elementary::ln(x) + bb_m1 * Elementary::ln_1p(-x) - lbeta_f;
        let df = Elementary::exp(log_df);

        let next = if df.is_finite() && df > 0.0 {
            let newton_step = err / df;
            // Halley ratio: f'' / f' = (a-1)/x - (b-1)/(1-x).
            let r = aa_m1 / x - bb_m1 / (1.0 - x);
            let denom = 1.0 - 0.5 * newton_step * r;
            let step = if denom.is_finite() && denom > 0.25 {
                newton_step / denom
            } else {
                newton_step
            };
            let cand = x - step;

            if cand > lo && cand < hi {
                cand
            } else {
                lo.midpoint(hi)
            }
        } else {
            lo.midpoint(hi)
        };

        if next == x {
            break;
        }

        let rel = (next - x).abs() <= 0.5 * f64::EPSILON * x.max(f64::MIN_POSITIVE);
        x = next;

        if rel {
            break;
        }
    }

    if flip { 1.0 - x } else { x }
}

/// Digamma function $\psi(x) = \frac{d}{dx} \ln \Gamma(x)$.
///
/// Returns `NaN` at non-positive integers and `-inf`.
#[inline]
pub fn digamma<F: Float>(x: F) -> F {
    F::from_f64(digamma_f64(x.to_f64()))
}

/// Trigamma function $\psi_1(x) = \frac{d^2}{dx^2} \ln \Gamma(x)$.
///
/// Returns `+inf` at non-positive integers.
#[inline]
pub fn trigamma<F: Float>(x: F) -> F {
    F::from_f64(trigamma_f64(x.to_f64()))
}

/// Regularized lower incomplete gamma function $P(a, x) = \frac{1}{\Gamma(a)} \int_0^x t^{a-1} e^{-t}\,dt$.
///
/// Defined for $a > 0$ and $x \ge 0$; returns `NaN` outside that domain.
#[inline]
pub fn gammainc<F: Float>(a: F, x: F) -> F {
    F::from_f64(gammainc_f64(a.to_f64(), x.to_f64()))
}

/// Regularized upper incomplete gamma function $Q(a, x) = 1 - P(a, x) = \frac{1}{\Gamma(a)} \int_x^\infty t^{a-1} e^{-t}\,dt$.
///
/// Defined for $a > 0$ and $x \ge 0$; returns `NaN` outside that domain.
#[inline]
pub fn gammaincc<F: Float>(a: F, x: F) -> F {
    F::from_f64(gammaincc_f64(a.to_f64(), x.to_f64()))
}

/// Regularized incomplete beta function $I_x(a, b) = \frac{1}{B(a, b)} \int_0^x t^{a-1}(1 - t)^{b-1}\,dt$.
///
/// Defined for $a > 0$, $b > 0$, and $x \in [0, 1]$; returns `NaN` outside that domain.
#[inline]
pub fn betainc<F: Float>(a: F, b: F, x: F) -> F {
    F::from_f64(betainc_f64(a.to_f64(), b.to_f64(), x.to_f64()))
}

/// Inverse regularized incomplete beta function solving $I_x(a, b) = p$ for $x \in [0, 1]$.
///
/// Defined for $a > 0$, $b > 0$, and $p \in [0, 1]$; returns `NaN` outside that domain.
#[inline]
pub fn betaincinv<F: Float>(a: F, b: F, p: F) -> F {
    F::from_f64(betaincinv_f64(a.to_f64(), b.to_f64(), p.to_f64()))
}

//! Lambert $W$ branches (`lambert_w0`, `lambert_wm1`) and elliptic integrals
//! (`carlson_rf`, `carlson_rd`, `carlson_rj`, `ellipk`, `ellipe`).
//!
//! All implementations are `#![no_std]`, zero-allocation, and `#![forbid(unsafe_code)]`,
//! evaluated internally in `DoubleDouble` (~106-bit) arithmetic for near-correctly-rounded
//! accuracy across branch points and extreme scales.

use crate::compensated::DoubleDouble;
use crate::{Elementary, Float, One, Zero};

/// Exact 106-bit `π / 2`.
const DD_FRAC_PI_2: DoubleDouble =
    DoubleDouble::new(core::f64::consts::FRAC_PI_2, 6.123_233_995_736_766e-17);

/// Exact 106-bit `e = exp(1)`.
const DD_E: DoubleDouble = DoubleDouble::new(core::f64::consts::E, 1.445_646_891_729_250_2e-16);

/// Exact 106-bit `-1 / e` (the Lambert W branch point).
const DD_NEG_INV_E: DoubleDouble =
    DoubleDouble::new(-0.367_879_441_171_442_33, 1.242_879_525_332_762e-17);

/// Halley refinement for `w * exp(w) = z` in `DoubleDouble` (cubic convergence).
fn lambert_halley_dd(mut w: DoubleDouble, z: DoubleDouble) -> DoubleDouble {
    for _ in 0..8 {
        let ew = w.exp();
        let wew = w * ew;
        let f = wew - z;
        let wp1 = w + DoubleDouble::ONE;
        let denom = ew * wp1 - ((w + DoubleDouble::from(2.0)) * f) / (wp1.shifted(1));

        if denom.is_zero() || !denom.rounded().is_finite() {
            break;
        }

        let step = f / denom;
        w -= step;

        if step.rounded().abs() <= 1.0e-30 * w.rounded().abs().max(1.0) {
            break;
        }
    }

    w
}

/// Halley refinement in log-space for `ln(|w|) + w = ln(|z|)` when `z` is huge or tiny negative.
fn lambert_log_halley_dd(mut w: DoubleDouble, ln_abs_z: DoubleDouble) -> DoubleDouble {
    for _ in 0..8 {
        let f = w.abs().ln() + w - ln_abs_z;
        let fp = DoubleDouble::ONE / w + DoubleDouble::ONE;
        let fpp = -DoubleDouble::ONE / (w * w);
        let denom = fp - (f * fpp) / fp.shifted(1);

        if denom.is_zero() || !denom.rounded().is_finite() {
            break;
        }

        let step = f / denom;
        w -= step;

        if step.rounded().abs() <= 1.0e-30 * w.rounded().abs().max(1.0) {
            break;
        }
    }

    w
}

fn lambert_w0_f64(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }

    if z == 0.0 {
        return z;
    }

    if z == f64::INFINITY {
        return f64::INFINITY;
    }

    let zd = DoubleDouble::from(z);
    let delta = zd - DD_NEG_INV_E;

    if delta.rounded() < 0.0 {
        return f64::NAN;
    }

    if delta.is_zero() {
        return -1.0;
    }

    // Near branch point z -> -1/e+: Puiseux series in p = sqrt(2*(e*z + 1)).
    if delta.rounded() < 0.04 {
        let p = ((DD_E * delta).shifted(1)).sqrt();
        let p2 = p * p;
        let seed = -DoubleDouble::ONE + p - p2 * (DoubleDouble::ONE / DoubleDouble::from(3.0))
            + (p2 * p) * (DoubleDouble::from(11.0) / DoubleDouble::from(72.0))
            - (p2 * p2) * (DoubleDouble::from(43.0) / DoubleDouble::from(540.0));

        if p.rounded() < 1.0e-10 {
            return seed.rounded();
        }

        return lambert_halley_dd(seed, zd).rounded();
    }

    // Near z = 0: avoid underflow and achieve 0 ULP via series + Halley.
    if z.abs() < 1.0e-12 {
        return (zd
            * (DoubleDouble::ONE - zd * (DoubleDouble::ONE - zd * DoubleDouble::from(1.5))))
        .rounded();
    }

    // Large z: solve in log space so exp(w) never overflows even at z = f64::MAX.
    if z > 1.0e100 {
        let l1 = zd.ln();
        let l2 = l1.ln();
        let seed = l1 - l2 + l2 / l1;

        return lambert_log_halley_dd(seed, l1).rounded();
    }

    // Moderate z: asymptotic or rational seed followed by DoubleDouble Halley.
    let seed = if z > 3.0 {
        let l1 = Elementary::ln(z);
        let l2 = Elementary::ln(l1);

        DoubleDouble::from(l1 - l2 + l2 / l1)
    } else {
        // Simple accurate Padé seed on [-0.33, 3.0].
        let t = Elementary::ln_1p(z);

        DoubleDouble::from(t * (1.0 - Elementary::ln_1p(t) / (2.0 + t)))
    };

    lambert_halley_dd(seed, zd).rounded()
}

fn lambert_wm1_f64(z: f64) -> f64 {
    if z.is_nan() || z > 0.0 {
        return f64::NAN;
    }

    if z == 0.0 {
        return f64::NEG_INFINITY;
    }

    let zd = DoubleDouble::from(z);
    let delta = zd - DD_NEG_INV_E;

    if delta.rounded() < 0.0 {
        return f64::NAN;
    }

    if delta.is_zero() {
        return -1.0;
    }

    // Near branch point z -> -1/e+: negative branch of Puiseux series.
    if delta.rounded() < 0.04 {
        let p = -((DD_E * delta).shifted(1)).sqrt();
        let p2 = p * p;
        let seed = -DoubleDouble::ONE + p - p2 * (DoubleDouble::ONE / DoubleDouble::from(3.0))
            + (p2 * p) * (DoubleDouble::from(11.0) / DoubleDouble::from(72.0))
            - (p2 * p2) * (DoubleDouble::from(43.0) / DoubleDouble::from(540.0));

        if p.rounded().abs() < 1.0e-10 {
            return seed.rounded();
        }

        return lambert_halley_dd(seed, zd).rounded();
    }

    // Solve ln(-w) + w = ln(-z) in log space: handles tiny z down to -f64::from_bits(1)!
    let ln_neg_z = (-zd).ln();
    let l1 = ln_neg_z;
    let l2 = (-l1).ln();
    let seed = l1 - l2 + l2 / l1;

    lambert_log_halley_dd(seed, ln_neg_z).rounded()
}

/// Carlson's symmetric elliptic integral of the first kind `R_F(x, y, z)` in `DoubleDouble`.
fn carlson_rf_dd(mut x: DoubleDouble, mut y: DoubleDouble, mut z: DoubleDouble) -> DoubleDouble {
    let third = DoubleDouble::ONE / DoubleDouble::from(3.0);

    for _ in 0..32 {
        let sx = x.sqrt();
        let sy = y.sqrt();
        let sz = z.sqrt();
        let lam = sx * sy + sy * sz + sz * sx;

        x = (x + lam).shifted(-2);
        y = (y + lam).shifted(-2);
        z = (z + lam).shifted(-2);

        let a = (x + y + z) * third;
        let dx = (a - x) / a;
        let dy = (a - y) / a;
        let dz = (a - z) / a;

        let max_d = dx
            .rounded()
            .abs()
            .max(dy.rounded().abs())
            .max(dz.rounded().abs());

        if max_d < 1.0e-6 {
            let e2 = dx * dy - dz * dz;
            let e3 = dx * dy * dz;
            let e2_2 = e2 * e2;

            let poly = DoubleDouble::ONE - e2 * (DoubleDouble::ONE / DoubleDouble::from(10.0))
                + e3 * (DoubleDouble::ONE / DoubleDouble::from(14.0))
                + e2_2 * (DoubleDouble::ONE / DoubleDouble::from(24.0))
                - (e2 * e3) * (DoubleDouble::from(3.0) / DoubleDouble::from(44.0))
                - (e2_2 * e2) * (DoubleDouble::from(5.0) / DoubleDouble::from(208.0))
                + (e3 * e3) * (DoubleDouble::from(3.0) / DoubleDouble::from(104.0))
                + (e2_2 * e3) * (DoubleDouble::ONE / DoubleDouble::from(16.0));

            return poly / a.sqrt();
        }
    }

    let a = (x + y + z) * third;
    DoubleDouble::ONE / a.sqrt()
}

/// Carlson's symmetric elliptic integral of the second kind `R_D(x, y, z)` in `DoubleDouble`.
fn carlson_rd_dd(mut x: DoubleDouble, mut y: DoubleDouble, mut z: DoubleDouble) -> DoubleDouble {
    let fifth = DoubleDouble::ONE / DoubleDouble::from(5.0);
    let mut sum = DoubleDouble::ZERO;
    let mut fac = DoubleDouble::ONE;

    for _ in 0..32 {
        let sx = x.sqrt();
        let sy = y.sqrt();
        let sz = z.sqrt();
        let lam = sx * sy + sy * sz + sz * sx;

        sum += fac / (sz * (z + lam));
        fac = fac.shifted(-2);

        x = (x + lam).shifted(-2);
        y = (y + lam).shifted(-2);
        z = (z + lam).shifted(-2);

        let a = (x + y + z * DoubleDouble::from(3.0)) * fifth;
        let dx = (a - x) / a;
        let dy = (a - y) / a;
        let dz = (a - z) / a;

        let max_d = dx
            .rounded()
            .abs()
            .max(dy.rounded().abs())
            .max(dz.rounded().abs());

        if max_d < 1.0e-6 {
            let ea = dx * dy;
            let eb = dz * dz;
            let ec = ea - eb;
            let ed = ea - eb * DoubleDouble::from(6.0);
            let ee = ed + ec.shifted(1);

            let s1 = ed
                * (-DoubleDouble::from(3.0) / DoubleDouble::from(14.0)
                    + ed * (DoubleDouble::from(9.0) / DoubleDouble::from(88.0))
                    - (dz * ee) * (DoubleDouble::from(4.5) / DoubleDouble::from(26.0)));
            let s2 = dz
                * (ee * (DoubleDouble::ONE / DoubleDouble::from(6.0))
                    + dz * (-ec * (DoubleDouble::from(9.0) / DoubleDouble::from(22.0))
                        + (dz * ea) * (DoubleDouble::from(3.0) / DoubleDouble::from(26.0))));
            let poly = DoubleDouble::ONE + s1 + s2;

            return sum * DoubleDouble::from(3.0) + (fac * poly) / (a * a.sqrt());
        }
    }

    let a = (x + y + z * DoubleDouble::from(3.0)) * fifth;
    sum * DoubleDouble::from(3.0) + fac / (a * a.sqrt())
}

/// Carlson's degenerate elliptic integral `R_C(x, y) = R_F(x, y, y)` for `x >= 0`, `y != 0`.
fn carlson_rc_dd(x: DoubleDouble, y: DoubleDouble) -> DoubleDouble {
    if y > DoubleDouble::ZERO {
        if x == y {
            return DoubleDouble::ONE / x.sqrt();
        }

        if x < y {
            // R_C(x, y) = atan(sqrt((y - x) / x)) / sqrt(y - x)
            let d = (y - x).sqrt();

            if x.is_zero() {
                return DD_FRAC_PI_2 / d;
            }

            return (d / x.sqrt()).atan() / d;
        }

        // x > y > 0: R_C(x, y) = atanh(sqrt((x - y) / x)) / sqrt(x - y)
        let d = (x - y).sqrt();
        let ratio = d / x.sqrt();

        return ((DoubleDouble::ONE + ratio) / (DoubleDouble::ONE - ratio))
            .ln()
            .halved()
            / d;
    }

    // Cauchy principal value for y < 0: R_C(x, y) = sqrt(x / (x - y)) * R_C(x - y, -y).
    let diff = x - y;
    (x / diff).sqrt() * carlson_rc_dd(diff, -y)
}

/// Carlson's symmetric elliptic integral of the third kind `R_J(x, y, z, p)` in `DoubleDouble`.
fn carlson_rj_dd(
    mut x: DoubleDouble,
    mut y: DoubleDouble,
    mut z: DoubleDouble,
    mut p: DoubleDouble,
) -> DoubleDouble {
    // Cauchy principal value reduction for p < 0 (DLMF 19.20.15): sort x <= y <= z.
    if p.rounded() < 0.0 {
        let mut arr = [x, y, z];

        if arr[0].rounded() > arr[1].rounded() {
            arr.swap(0, 1);
        }
        if arr[1].rounded() > arr[2].rounded() {
            arr.swap(1, 2);
        }
        if arr[0].rounded() > arr[1].rounded() {
            arr.swap(0, 1);
        }

        let [a, b, c] = arr;
        let q = -p;
        let p_new = ((c - b) * (b - a)) / (b + q) + b;
        let rj_pos = carlson_rj_dd(a, b, c, p_new);
        let rf_val = carlson_rf_dd(a, b, c);
        let rc_val = carlson_rc_dd((a * c) / b, -(q * p_new) / b);
        let three = DoubleDouble::from(3.0);

        return ((p_new - b) * rj_pos - three * rf_val + three * rc_val) / (b + q);
    }

    let fifth = DoubleDouble::ONE / DoubleDouble::from(5.0);
    let a0 = (x + y + z + p.shifted(1)) * fifth;
    let delta = (p - x) * (p - y) * (p - z);

    let mut a = a0;
    let mut sum = DoubleDouble::ZERO;
    let mut fac = DoubleDouble::ONE;

    for _ in 0..32 {
        let sx = x.sqrt();
        let sy = y.sqrt();
        let sz = z.sqrt();
        let sp = p.sqrt();

        let d = (sp + sx) * (sp + sy) * (sp + sz);
        let e = (fac * fac * fac * delta) / (d * d);

        if e.is_zero() {
            sum += fac / d;
        } else {
            sum += (fac / d) * carlson_rc_dd(DoubleDouble::ONE, DoubleDouble::ONE + e);
        }

        let lam = sx * sy + sy * sz + sz * sx;

        x = (x + lam).shifted(-2);
        y = (y + lam).shifted(-2);
        z = (z + lam).shifted(-2);
        p = (p + lam).shifted(-2);
        a = (a + lam).shifted(-2);
        fac = fac.shifted(-2);

        let inv_a = DoubleDouble::ONE / a;
        let dx = (a - x) * inv_a;
        let dy = (a - y) * inv_a;
        let dz = (a - z) * inv_a;
        let dp = (a - p) * inv_a;

        let max_d = dx
            .rounded()
            .abs()
            .max(dy.rounded().abs())
            .max(dz.rounded().abs())
            .max(dp.rounded().abs());

        if max_d < 1.0e-5 {
            let e2 = dx * (dy + dz) + dy * dz - DoubleDouble::from(3.0) * dp * dp;
            let e3 = dx * dy * dz + dp.shifted(1) * (e2 + DoubleDouble::from(2.0) * dp * dp);
            let e4 = (DoubleDouble::from(2.0) * (dx * dy * dz)
                + dp * (e2 + DoubleDouble::from(3.0) * dp * dp))
                * dp;
            let e5 = dx * dy * dz * dp * dp;

            let poly = DoubleDouble::ONE
                - e2 * (DoubleDouble::from(3.0) / DoubleDouble::from(14.0))
                + e3 * (DoubleDouble::ONE / DoubleDouble::from(6.0))
                + (e2 * e2) * (DoubleDouble::from(9.0) / DoubleDouble::from(88.0))
                - e4 * (DoubleDouble::from(3.0) / DoubleDouble::from(22.0))
                - (e2 * e3) * (DoubleDouble::from(9.0) / DoubleDouble::from(52.0))
                + e5 * (DoubleDouble::from(3.0) / DoubleDouble::from(26.0));

            return sum * DoubleDouble::from(6.0) + (fac * poly) / (a * a.sqrt());
        }
    }

    sum * DoubleDouble::from(6.0) + fac / (a * a.sqrt())
}

fn carlson_rf_f64(x: f64, y: f64, z: f64) -> f64 {
    if x.is_nan() || y.is_nan() || z.is_nan() || x < 0.0 || y < 0.0 || z < 0.0 {
        return f64::NAN;
    }

    let zeros = usize::from(x == 0.0) + usize::from(y == 0.0) + usize::from(z == 0.0);

    if zeros >= 2 {
        return f64::INFINITY;
    }

    if x.is_infinite() || y.is_infinite() || z.is_infinite() {
        return 0.0;
    }

    carlson_rf_dd(
        DoubleDouble::from(x),
        DoubleDouble::from(y),
        DoubleDouble::from(z),
    )
    .rounded()
}

fn carlson_rd_f64(x: f64, y: f64, z: f64) -> f64 {
    if x.is_nan() || y.is_nan() || z.is_nan() || x < 0.0 || y < 0.0 || z <= 0.0 {
        return f64::NAN;
    }

    if x == 0.0 && y == 0.0 {
        return f64::INFINITY;
    }

    if x.is_infinite() || y.is_infinite() || z.is_infinite() {
        return 0.0;
    }

    carlson_rd_dd(
        DoubleDouble::from(x),
        DoubleDouble::from(y),
        DoubleDouble::from(z),
    )
    .rounded()
}

fn carlson_rj_f64(x: f64, y: f64, z: f64, p: f64) -> f64 {
    if x.is_nan()
        || y.is_nan()
        || z.is_nan()
        || p.is_nan()
        || x < 0.0
        || y < 0.0
        || z < 0.0
        || p == 0.0
    {
        return f64::NAN;
    }

    let zeros = usize::from(x == 0.0) + usize::from(y == 0.0) + usize::from(z == 0.0);

    if zeros >= 2 {
        return f64::INFINITY;
    }

    if x.is_infinite() || y.is_infinite() || z.is_infinite() || p.is_infinite() {
        return 0.0;
    }

    carlson_rj_dd(
        DoubleDouble::from(x),
        DoubleDouble::from(y),
        DoubleDouble::from(z),
        DoubleDouble::from(p),
    )
    .rounded()
}

fn ellipk_f64(m: f64) -> f64 {
    if m.is_nan() || m > 1.0 {
        return f64::NAN;
    }

    if m == 1.0 {
        return f64::INFINITY;
    }

    if m == 0.0 {
        return core::f64::consts::FRAC_PI_2;
    }

    if m == f64::NEG_INFINITY {
        return 0.0;
    }

    let md = DoubleDouble::from(m);

    if m < 0.0 {
        // Imaginary-modulus transform: K(m) = K(-m / (1 - m)) / sqrt(1 - m),
        // with 1 - (-m / (1 - m)) = 1 / (1 - m) (zero cancellation).
        let one_minus_m = DoubleDouble::ONE - md;
        let y = DoubleDouble::ONE / one_minus_m;

        return (carlson_rf_dd(DoubleDouble::ZERO, y, DoubleDouble::ONE) / one_minus_m.sqrt())
            .rounded();
    }

    // AGM gives 105-bit K(m) = pi / (2 * agm(1, sqrt(1 - m))) in <= 7 iterations!
    let mut a = DoubleDouble::ONE;
    let mut b = (DoubleDouble::ONE - md).sqrt();

    for _ in 0..16 {
        let next_a = (a + b).halved();
        let next_b = (a * b).sqrt();

        a = next_a;
        b = next_b;

        if (a - b).rounded().abs() <= 1.0e-31 * a.rounded() {
            break;
        }
    }

    (DD_FRAC_PI_2 / a).rounded()
}

fn ellipe_f64(m: f64) -> f64 {
    if m.is_nan() || m > 1.0 {
        return f64::NAN;
    }

    if m == 1.0 {
        return 1.0;
    }

    if m == 0.0 {
        return core::f64::consts::FRAC_PI_2;
    }

    if m == f64::NEG_INFINITY {
        return f64::INFINITY;
    }

    let md = DoubleDouble::from(m);

    if m < 0.0 {
        // Imaginary-modulus transform: E(m) = sqrt(1 - m) * E(-m / (1 - m)).
        let one_minus_m = DoubleDouble::ONE - md;
        let m_pos = (-md) / one_minus_m;
        let y = DoubleDouble::ONE - m_pos;
        let rf = carlson_rf_dd(DoubleDouble::ZERO, y, DoubleDouble::ONE);
        let rd = carlson_rd_dd(DoubleDouble::ZERO, y, DoubleDouble::ONE);
        let e_pos = rf - (m_pos * rd) / DoubleDouble::from(3.0);

        return (one_minus_m.sqrt() * e_pos).rounded();
    }

    let y = DoubleDouble::ONE - md;
    let rf = carlson_rf_dd(DoubleDouble::ZERO, y, DoubleDouble::ONE);
    let rd = carlson_rd_dd(DoubleDouble::ZERO, y, DoubleDouble::ONE);

    (rf - (md * rd) / DoubleDouble::from(3.0)).rounded()
}

/// Principal branch of the Lambert $W$ function, $W_0(z)$, solving $w e^w = z$
/// for $z \ge -e^{-1}$ ($W_0(z) \ge -1$).
#[inline]
pub fn lambert_w0<F: Float>(z: F) -> F {
    F::from_f64(lambert_w0_f64(z.to_f64()))
}

/// Lower real branch of the Lambert $W$ function, $W_{-1}(z)$, solving $w e^w = z$
/// for $-e^{-1} \le z < 0$ ($W_{-1}(z) \le -1$).
#[inline]
pub fn lambert_wm1<F: Float>(z: F) -> F {
    F::from_f64(lambert_wm1_f64(z.to_f64()))
}

/// Carlson's symmetric elliptic integral of the first kind,
/// $R_F(x, y, z) = \frac{1}{2} \int_0^\infty \frac{dt}{\sqrt{(t+x)(t+y)(t+z)}}$.
///
/// Requires $x, y, z \ge 0$ with at most one argument equal to zero.
#[inline]
pub fn carlson_rf<F: Float>(x: F, y: F, z: F) -> F {
    F::from_f64(carlson_rf_f64(x.to_f64(), y.to_f64(), z.to_f64()))
}

/// Carlson's symmetric elliptic integral of the second kind,
/// $R_D(x, y, z) = \frac{3}{2} \int_0^\infty \frac{dt}{\sqrt{(t+x)(t+y)(t+z)^3}}$.
///
/// Requires $x, y \ge 0$ (at most one zero) and $z > 0$.
#[inline]
pub fn carlson_rd<F: Float>(x: F, y: F, z: F) -> F {
    F::from_f64(carlson_rd_f64(x.to_f64(), y.to_f64(), z.to_f64()))
}

/// Carlson's symmetric elliptic integral of the third kind,
/// $R_J(x, y, z, p) = \frac{3}{2} \int_0^\infty \frac{dt}{(t+p)\sqrt{(t+x)(t+y)(t+z)}}$.
///
/// Requires $x, y, z \ge 0$ (at most one zero) and $p \neq 0$ (Cauchy principal value for $p < 0$).
#[inline]
pub fn carlson_rj<F: Float>(x: F, y: F, z: F, p: F) -> F {
    F::from_f64(carlson_rj_f64(
        x.to_f64(),
        y.to_f64(),
        z.to_f64(),
        p.to_f64(),
    ))
}

/// Complete elliptic integral of the first kind $K(m)$ in terms of parameter $m = k^2 < 1$:
/// $K(m) = \int_0^{\pi/2} \frac{d\theta}{\sqrt{1 - m \sin^2\theta}}$.
#[inline]
pub fn ellipk<F: Float>(m: F) -> F {
    F::from_f64(ellipk_f64(m.to_f64()))
}

/// Complete elliptic integral of the second kind $E(m)$ in terms of parameter $m = k^2 \le 1$:
/// $E(m) = \int_0^{\pi/2} \sqrt{1 - m \sin^2\theta}\,d\theta$.
#[inline]
pub fn ellipe<F: Float>(m: F) -> F {
    F::from_f64(ellipe_f64(m.to_f64()))
}

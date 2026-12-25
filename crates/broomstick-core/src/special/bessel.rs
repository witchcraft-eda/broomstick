//! Ordinary and modified Bessel functions of integer order (`j0`, `j1`, `jn`,
//! `y0`, `y1`, `yn`, `i0`, `i1`, `i_n`, `k0`, `k1`, `kn`, and exponentially
//! scaled `i0e`, `i1e`, `k0e`, `k1e`).
//!
//! Evaluated in `DoubleDouble` (~106-bit) arithmetic using power series,
//! Hankel asymptotic expansions, Thompson–Barnett continued fractions, and
//! stabilized forward/Miller backward recurrences for zero-allocation `#![no_std]`
//! precision across the full floating-point domain.

use crate::compensated::DoubleDouble;
use crate::scaled::{exp_product, scale_pow2};
use crate::{Elementary, Float, One, Zero};

use super::erf_gamma::DD_EULER_GAMMA;

/// Exact 106-bit `π / 2`.
const DD_FRAC_PI_2: DoubleDouble =
    DoubleDouble::new(core::f64::consts::FRAC_PI_2, 6.123_233_995_736_766e-17);

/// Exact 106-bit `2 / π`.
const DD_FRAC_2_PI: DoubleDouble =
    DoubleDouble::new(core::f64::consts::FRAC_2_PI, 3.978_564_029_360_731e-17);

/// Exact 106-bit `π / 4`.
const DD_FRAC_PI_4: DoubleDouble =
    DoubleDouble::new(core::f64::consts::FRAC_PI_4, 3.061_616_997_868_383e-17);

/// Exact 106-bit `3π / 4`.
const DD_THREE_FRAC_PI_4: DoubleDouble =
    DoubleDouble::new(2.356_194_490_192_345, -7.835_890_718_250_093e-17);

/// Exact 106-bit `1 / (2π)`.
const DD_INV_TAU: DoubleDouble =
    DoubleDouble::new(0.159_154_943_091_895_35, -1.031_987_064_981_608_7e-17);

/// Hankel asymptotic expansion `(P_nu(x), Q_nu(x))` in `DoubleDouble` for `x > 22` and `nu in {0, 1}`.
fn hankel_pq_dd(nu: i32, x: DoubleDouble) -> (DoubleDouble, DoubleDouble) {
    let four_nu2 = DoubleDouble::from(f64::from(4 * nu * nu));
    let eight_x = x.shifted(3);

    let mut p = DoubleDouble::ONE;
    let mut q = DoubleDouble::ZERO;
    let mut term = DoubleDouble::ONE;
    let mut prev_abs = f64::INFINITY;

    for k in 1..=36_i32 {
        let odd = f64::from(2 * k - 1);
        let num = four_nu2 - DoubleDouble::from(odd * odd);
        let factor = num / (DoubleDouble::from(f64::from(k)) * eight_x);
        let next = term * factor;
        let next_abs = next.rounded().abs();

        if next_abs > prev_abs && k > 4 {
            break;
        }

        prev_abs = next_abs;
        term = next;

        if k % 2 == 1 {
            if ((k - 1) / 2) % 2 == 0 {
                q += term;
            } else {
                q -= term;
            }
        } else if (k / 2) % 2 == 0 {
            p += term;
        } else {
            p -= term;
        }

        if next_abs <= 1.0e-30 {
            break;
        }
    }

    (p, q)
}

/// Evaluate `(J_0(x), Y_0(x))` for positive finite `x` in `DoubleDouble`.
fn j0_y0_pos_dd(x: f64) -> (DoubleDouble, DoubleDouble) {
    let xd = DoubleDouble::from(x);

    if x <= 22.0 {
        let z = (xd * xd).shifted(-2);
        let mut j_term = DoubleDouble::ONE;
        let mut j_sum = DoubleDouble::ONE;
        let mut y_sum = DoubleDouble::ZERO;
        let mut harmonic = DoubleDouble::ZERO;

        for k in 1..=70_i32 {
            let kf = DoubleDouble::from(f64::from(k));
            let inv_k = DoubleDouble::ONE / kf;

            j_term = -(j_term * z) * inv_k * inv_k;
            harmonic += inv_k;
            j_sum += j_term;
            y_sum += j_term * harmonic;

            if j_term.rounded().abs() <= 1.0e-33 * j_sum.rounded().abs().max(1.0) {
                break;
            }
        }

        let log_half_x = xd.halved().ln();
        let y0 = DD_FRAC_2_PI * ((log_half_x + DD_EULER_GAMMA) * j_sum - y_sum);

        return (j_sum, y0);
    }

    let (p, q) = hankel_pq_dd(0, xd);
    let (s, c) = (xd - DD_FRAC_PI_4).sin_cos();
    let amp = (DD_FRAC_2_PI / xd).sqrt();

    (amp * (p * c - q * s), amp * (p * s + q * c))
}

/// Evaluate `(J_1(x), Y_1(x))` for positive finite `x` in `DoubleDouble`.
fn j1_y1_pos_dd(x: f64) -> (DoubleDouble, DoubleDouble) {
    let xd = DoubleDouble::from(x);

    if x <= 22.0 {
        let half_x = xd.halved();
        let z = half_x * half_x;
        let mut term = DoubleDouble::ONE;
        let mut j_sum = DoubleDouble::ONE;
        let mut harmonic = DoubleDouble::ZERO;
        let mut y_sum = DoubleDouble::ONE;

        for k in 1..=70_i32 {
            let kf = DoubleDouble::from(f64::from(k));
            let k1 = DoubleDouble::from(f64::from(k + 1));

            term = -(term * z) / (kf * k1);
            harmonic += DoubleDouble::ONE / kf;
            let h_pair = harmonic.shifted(1) + DoubleDouble::ONE / k1;

            j_sum += term;
            y_sum += term * h_pair;

            if term.rounded().abs() <= 1.0e-33 * j_sum.rounded().abs().max(1.0) {
                break;
            }
        }

        let j1 = half_x * j_sum;
        let log_half_x = half_x.ln();
        let y1 = DD_FRAC_2_PI
            * ((log_half_x + DD_EULER_GAMMA) * j1
                - DoubleDouble::ONE / xd
                - half_x.halved() * y_sum);

        return (j1, y1);
    }

    let (p, q) = hankel_pq_dd(1, xd);
    let (s, c) = (xd - DD_THREE_FRAC_PI_4).sin_cos();
    let amp = (DD_FRAC_2_PI / xd).sqrt();

    (amp * (p * c - q * s), amp * (p * s + q * c))
}

fn j0_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }

    let ax = x.abs();

    if ax == 0.0 {
        return 1.0;
    }

    if ax.is_infinite() {
        return 0.0;
    }

    if ax < 1.0e-10 {
        return 1.0 - 0.25 * ax * ax;
    }

    j0_y0_pos_dd(ax).0.rounded()
}

fn j1_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }

    if x == 0.0 {
        return x;
    }

    if x.is_infinite() {
        return 0.0_f64.copysign(x);
    }

    let ax = x.abs();

    if ax < 1.0e-10 {
        return 0.5 * x;
    }

    let mag = j1_y1_pos_dd(ax).0.rounded();

    if x.is_sign_negative() { -mag } else { mag }
}

fn y0_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }

    if x == 0.0 {
        return f64::NEG_INFINITY;
    }

    if x.is_infinite() {
        return 0.0;
    }

    j0_y0_pos_dd(x).1.rounded()
}

fn y1_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }

    if x == 0.0 {
        return f64::NEG_INFINITY;
    }

    if x.is_infinite() {
        return 0.0;
    }

    j1_y1_pos_dd(x).1.rounded()
}

fn jn_f64(n: i32, x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }

    let neg_n = n < 0;
    let order = n.unsigned_abs();
    let mut sign = if neg_n && (order & 1) == 1 { -1.0 } else { 1.0 };

    if x.is_sign_negative() && (order & 1) == 1 {
        sign = -sign;
    }

    let ax = x.abs();

    if order == 0 {
        return j0_f64(ax);
    }

    if order == 1 {
        let v = j1_f64(ax);
        return if sign < 0.0 { -v } else { v };
    }

    if ax == 0.0 {
        return 0.0_f64.copysign(sign);
    }

    if ax.is_infinite() {
        return 0.0;
    }

    let xd = DoubleDouble::from(ax);
    let two_over_x = DoubleDouble::from(2.0) / xd;

    // Forward recurrence is stable when x > order.
    if ax > f64::from(order) {
        let mut jm1 = j0_y0_pos_dd(ax).0;
        let mut j0 = j1_y1_pos_dd(ax).0;

        for k in 1..order {
            let next = DoubleDouble::from(f64::from(k)) * two_over_x * j0 - jm1;
            jm1 = j0;
            j0 = next;
        }

        let res = j0.rounded();
        return if sign < 0.0 { -res } else { res };
    }

    // Miller's backward recurrence for order >= x (unconditionally stable, rescaled against overflow).
    let nf = f64::from(order);
    let extra = (2.5 * Elementary::sqrt(nf) + 48.0) as u32;
    let start = ((order + extra) | 1) + 1; // even starting index > order

    let mut jp1 = DoubleDouble::ZERO;
    let mut jk = DoubleDouble::from(1.0e-100);
    let mut target = DoubleDouble::ZERO;
    let mut norm_sum = DoubleDouble::ZERO;
    let mut scale_exp: i32 = 0;

    for k in (1..=start).rev() {
        let jm1 = DoubleDouble::from(f64::from(k)) * two_over_x * jk - jp1;
        jp1 = jk;
        jk = jm1;

        if k - 1 == order {
            target = jk;
            scale_exp = 0;
        }

        if (k - 1) > 0 && ((k - 1) & 1) == 0 {
            norm_sum += jk.shifted(1);
        }

        let mag = jk.rounded().abs();

        if mag > 1.0e150 {
            jp1 = jp1.shifted(-512);
            jk = jk.shifted(-512);
            norm_sum = norm_sum.shifted(-512);

            if k - 1 <= order {
                target = target.shifted(-512);
            } else {
                scale_exp = scale_exp.saturating_sub(512);
            }
        }
    }

    norm_sum += jk; // J_0(x) + 2 * sum_{m>=1} J_{2m}(x) = 1

    if norm_sum.is_zero() || target.is_zero() {
        return 0.0_f64.copysign(sign);
    }

    let ratio = (target / norm_sum).rounded();
    let res = if scale_exp != 0 {
        scale_pow2(ratio, scale_exp)
    } else {
        ratio
    };

    if sign < 0.0 { -res } else { res }
}

fn yn_f64(n: i32, x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }

    let neg_n = n < 0;
    let order = n.unsigned_abs();
    let sign = if neg_n && (order & 1) == 1 { -1.0 } else { 1.0 };

    if order == 0 {
        return y0_f64(x);
    }

    if order == 1 {
        let v = y1_f64(x);
        return if sign < 0.0 { -v } else { v };
    }

    if x == 0.0 {
        return if sign < 0.0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
    }

    if x.is_infinite() {
        return 0.0;
    }

    let two_over_x = DoubleDouble::from(2.0) / DoubleDouble::from(x);
    let mut ym1 = j0_y0_pos_dd(x).1;
    let mut yk = j1_y1_pos_dd(x).1;

    for k in 1..order {
        let next = DoubleDouble::from(f64::from(k)) * two_over_x * yk - ym1;
        ym1 = yk;
        yk = next;

        if !yk.rounded().is_finite() {
            return if (yk.rounded() < 0.0) ^ (sign < 0.0) {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
    }

    let res = yk.rounded();

    if sign < 0.0 { -res } else { res }
}

/// Evaluate exponentially scaled `I_0e(x) = exp(-|x|) * I_0(x)` and `I_1e(x) = exp(-|x|) * I_1(x)`
/// for `x >= 0` in `DoubleDouble`.
fn i0e_i1e_nonneg_dd(x: f64) -> (DoubleDouble, DoubleDouble) {
    let xd = DoubleDouble::from(x);

    if x <= 25.0 {
        let half_x = xd.halved();
        let z = half_x * half_x;

        let mut t0 = DoubleDouble::ONE;
        let mut s0 = DoubleDouble::ONE;
        let mut t1 = DoubleDouble::ONE;
        let mut s1 = DoubleDouble::ONE;

        for k in 1..=80_i32 {
            let kf = DoubleDouble::from(f64::from(k));
            let k1 = DoubleDouble::from(f64::from(k + 1));

            t0 = (t0 * z) / (kf * kf);
            t1 = (t1 * z) / (kf * k1);
            s0 += t0;
            s1 += t1;

            if t0.rounded() <= 1.0e-33 * s0.rounded() {
                break;
            }
        }

        let emx = (-xd).exp();

        return (s0 * emx, (half_x * s1) * emx);
    }

    // Asymptotic expansion: I_nu_e(x) ~ (1 / sqrt(2*pi*x)) * sum_{k>=0} prod (4nu^2 - (2j-1)^2) / (k! (-8x)^k)
    let neg_eight_x = (-xd).shifted(3);
    let amp = (DD_INV_TAU / xd).sqrt();

    let eval_asymp = |nu: i32| -> DoubleDouble {
        let four_nu2 = DoubleDouble::from(f64::from(4 * nu * nu));
        let mut sum = DoubleDouble::ONE;
        let mut term = DoubleDouble::ONE;
        let mut prev_abs = f64::INFINITY;

        for k in 1..=36_i32 {
            let odd = f64::from(2 * k - 1);
            let num = four_nu2 - DoubleDouble::from(odd * odd);
            let next = (term * num) / (DoubleDouble::from(f64::from(k)) * neg_eight_x);
            let next_abs = next.rounded().abs();

            if next_abs > prev_abs && k > 4 {
                break;
            }

            prev_abs = next_abs;
            term = next;
            sum += term;

            if next_abs <= 1.0e-30 {
                break;
            }
        }

        amp * sum
    };

    (eval_asymp(0), eval_asymp(1))
}

/// Evaluate exponentially scaled `(K_0e(x), K_1e(x))` for positive finite `x` in `DoubleDouble`.
fn k0e_k1e_pos_dd(x: f64) -> (DoubleDouble, DoubleDouble) {
    let xd = DoubleDouble::from(x);

    // Up to x = 8.0, cancellation in K_0(x) is at most e^(2x) <= 9e6 (~23 bits
    // out of 106), leaving > 80 accurate bits; above x = 8.0, Thompson–Barnett
    // CF2 converges to 100 bits in < 40 iterations without intermediate overflow.
    if x <= 8.0 {
        let half_x = xd.halved();
        let z = half_x * half_x;

        let mut t0 = DoubleDouble::ONE;
        let mut i0 = DoubleDouble::ONE;
        let mut h0_sum = DoubleDouble::ZERO;

        let mut t1 = DoubleDouble::ONE;
        let mut i1_s = DoubleDouble::ONE;
        let mut h1_sum = DoubleDouble::ONE;

        let mut harmonic = DoubleDouble::ZERO;

        for k in 1..=50_i32 {
            let kf = DoubleDouble::from(f64::from(k));
            let k1 = DoubleDouble::from(f64::from(k + 1));

            t0 = (t0 * z) / (kf * kf);
            t1 = (t1 * z) / (kf * k1);
            harmonic += DoubleDouble::ONE / kf;

            i0 += t0;
            h0_sum += t0 * harmonic;
            i1_s += t1;
            h1_sum += t1 * (harmonic.shifted(1) + DoubleDouble::ONE / k1);

            if t0.rounded() <= 1.0e-34 * i0.rounded() {
                break;
            }
        }

        let i1 = half_x * i1_s;
        let log_plus_gamma = half_x.ln() + DD_EULER_GAMMA;
        let k0 = -log_plus_gamma * i0 + h0_sum;
        let k1 = DoubleDouble::ONE / xd + log_plus_gamma * i1 - half_x.halved() * h1_sum;
        let ex = xd.exp();

        return (k0 * ex, k1 * ex);
    }

    // Thompson–Barnett (1987) CF2 + summation in DoubleDouble: unconditionally
    // convergent with zero cancellation for all x > 2.
    let mut b = (DoubleDouble::ONE + xd).shifted(1);
    let mut d = DoubleDouble::ONE / b;
    let mut h = d;
    let mut delh = d;
    let mut q1 = DoubleDouble::ZERO;
    let mut q2 = DoubleDouble::ONE;
    let a1 = DoubleDouble::from(0.25);
    let mut q = a1;
    let mut c = a1;
    let mut a = -a1;
    let mut s = DoubleDouble::ONE + q * delh;

    for i in 2..=600_i32 {
        a -= DoubleDouble::from(f64::from(2 * (i - 1)));
        c = (-a * c) / DoubleDouble::from(f64::from(i));

        let q_new = (q1 - b * q2) / a;
        q1 = q2;
        q2 = q_new;
        q += c * q_new;

        b += DoubleDouble::from(2.0);
        d = DoubleDouble::ONE / (b + a * d);
        delh = (b * d - DoubleDouble::ONE) * delh;
        h += delh;

        let dels = q * delh;
        s += dels;

        if dels.rounded().abs() <= 1.0e-31 * s.rounded().abs() {
            break;
        }
    }

    h *= a1;

    let k0e = (DD_FRAC_PI_2 / xd).sqrt() / s;
    let k1e = k0e * (DoubleDouble::from(0.5) + xd - h) / xd;

    (k0e, k1e)
}

fn i0e_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }

    let ax = x.abs();

    if ax == 0.0 {
        return 1.0;
    }

    if ax.is_infinite() {
        return 0.0;
    }

    i0e_i1e_nonneg_dd(ax).0.rounded()
}

fn i1e_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }

    if x == 0.0 {
        return x;
    }

    if x.is_infinite() {
        return 0.0_f64.copysign(x);
    }

    let mag = i0e_i1e_nonneg_dd(x.abs()).1.rounded();

    if x.is_sign_negative() { -mag } else { mag }
}

fn i0_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }

    let ax = x.abs();

    if ax == 0.0 {
        return 1.0;
    }

    if ax.is_infinite() || ax > 714.0 {
        return f64::INFINITY;
    }

    let scaled = i0e_i1e_nonneg_dd(ax).0;

    if ax <= 700.0 {
        (scaled * DoubleDouble::from(ax).exp()).rounded()
    } else {
        exp_product(ax, scaled.rounded(), Elementary::exp)
    }
}

fn i1_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }

    if x == 0.0 {
        return x;
    }

    let ax = x.abs();

    if ax.is_infinite() || ax > 714.0 {
        return f64::INFINITY.copysign(x);
    }

    let scaled = i0e_i1e_nonneg_dd(ax).1;
    let mag = if ax <= 700.0 {
        (scaled * DoubleDouble::from(ax).exp()).rounded()
    } else {
        exp_product(ax, scaled.rounded(), Elementary::exp)
    };

    if x.is_sign_negative() { -mag } else { mag }
}

fn i_n_f64(n: i32, x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }

    let order = n.unsigned_abs();
    let sign = if x.is_sign_negative() && (order & 1) == 1 {
        -1.0
    } else {
        1.0
    };
    let ax = x.abs();

    if order == 0 {
        return i0_f64(ax);
    }

    if order == 1 {
        let v = i1_f64(ax);
        return if sign < 0.0 { -v } else { v };
    }

    if ax == 0.0 {
        return 0.0_f64.copysign(sign);
    }

    if ax.is_infinite() || ax > 715.0 {
        return f64::INFINITY.copysign(sign);
    }

    // Miller's backward recurrence: I_{k-1}(x) = (2k/x) I_k(x) + I_{k+1}(x)
    // has strictly positive terms -> unconditionally stable.
    let extra = (2.5 * Elementary::sqrt(f64::from(order) + ax) + 48.0) as u32;
    let start = order + extra;
    let two_over_x = DoubleDouble::from(2.0) / DoubleDouble::from(ax);

    let mut ip1 = DoubleDouble::ZERO;
    let mut ik = DoubleDouble::from(1.0e-100);
    let mut target = DoubleDouble::ZERO;
    let mut scale_exp: i32 = 0;

    for k in (1..=start).rev() {
        let im1 = DoubleDouble::from(f64::from(k)) * two_over_x * ik + ip1;
        ip1 = ik;
        ik = im1;

        if k - 1 == order {
            target = ik;
            scale_exp = 0;
        }

        if ik.rounded() > 1.0e150 {
            ip1 = ip1.shifted(-512);
            ik = ik.shifted(-512);

            if k - 1 <= order {
                target = target.shifted(-512);
            } else {
                scale_exp = scale_exp.saturating_sub(512);
            }
        }
    }

    if ik.is_zero() || target.is_zero() {
        return 0.0_f64.copysign(sign);
    }

    let ratio = target / ik;
    let i0e = i0e_i1e_nonneg_dd(ax).0;
    let scaled_in = ratio * i0e;
    let mag = if ax <= 700.0 && scale_exp == 0 {
        (scaled_in * DoubleDouble::from(ax).exp()).rounded()
    } else {
        let log_val = DoubleDouble::from(ax)
            + scaled_in.ln()
            + DoubleDouble::from(f64::from(scale_exp)) * crate::compensated::DD_LN_2;

        log_val.exp().rounded()
    };

    if sign < 0.0 { -mag } else { mag }
}

fn k0e_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }

    if x == 0.0 {
        return f64::INFINITY;
    }

    if x.is_infinite() {
        return 0.0;
    }

    k0e_k1e_pos_dd(x).0.rounded()
}

fn k1e_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }

    if x == 0.0 {
        return f64::INFINITY;
    }

    if x.is_infinite() {
        return 0.0;
    }

    k0e_k1e_pos_dd(x).1.rounded()
}

fn k0_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }

    if x == 0.0 {
        return f64::INFINITY;
    }

    if x.is_infinite() || x > 745.0 {
        return 0.0;
    }

    let k0e = k0e_k1e_pos_dd(x).0;

    if x <= 700.0 {
        (k0e * (-DoubleDouble::from(x)).exp()).rounded()
    } else {
        exp_product(-x, k0e.rounded(), Elementary::exp)
    }
}

fn k1_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }

    if x == 0.0 {
        return f64::INFINITY;
    }

    if x.is_infinite() || x > 745.0 {
        return 0.0;
    }

    let k1e = k0e_k1e_pos_dd(x).1;

    if x <= 700.0 {
        (k1e * (-DoubleDouble::from(x)).exp()).rounded()
    } else {
        exp_product(-x, k1e.rounded(), Elementary::exp)
    }
}

fn kn_f64(n: i32, x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }

    let order = n.unsigned_abs();

    if order == 0 {
        return k0_f64(x);
    }

    if order == 1 {
        return k1_f64(x);
    }

    if x == 0.0 {
        return f64::INFINITY;
    }

    if x.is_infinite() {
        return 0.0;
    }

    // Forward recurrence on exponentially scaled K_k_e(x) has strictly positive terms
    // and avoids premature underflow for large x before multiplying by exp(-x).
    let (mut km1, mut kk) = k0e_k1e_pos_dd(x);
    let two_over_x = DoubleDouble::from(2.0) / DoubleDouble::from(x);
    let mut scale_exp: i32 = 0;

    for k in 1..order {
        let next = DoubleDouble::from(f64::from(k)) * two_over_x * kk + km1;
        km1 = kk;
        kk = next;

        if kk.rounded() > 1.0e150 {
            km1 = km1.shifted(-512);
            kk = kk.shifted(-512);
            scale_exp = scale_exp.saturating_add(512);
        }
    }

    if x <= 700.0 && scale_exp == 0 {
        (kk * (-DoubleDouble::from(x)).exp()).rounded()
    } else {
        let log_val = kk.ln() - DoubleDouble::from(x)
            + DoubleDouble::from(f64::from(scale_exp)) * crate::compensated::DD_LN_2;

        log_val.exp().rounded()
    }
}

/// Bessel function of the first kind of order 0, $J_0(x)$.
#[inline]
pub fn j0<F: Float>(x: F) -> F {
    F::from_f64(j0_f64(x.to_f64()))
}

/// Bessel function of the first kind of order 1, $J_1(x)$.
#[inline]
pub fn j1<F: Float>(x: F) -> F {
    F::from_f64(j1_f64(x.to_f64()))
}

/// Bessel function of the first kind of integer order $n$, $J_n(x)$.
#[inline]
pub fn jn<F: Float>(n: i32, x: F) -> F {
    F::from_f64(jn_f64(n, x.to_f64()))
}

/// Bessel function of the second kind of order 0, $Y_0(x)$ ($x > 0$).
#[inline]
pub fn y0<F: Float>(x: F) -> F {
    F::from_f64(y0_f64(x.to_f64()))
}

/// Bessel function of the second kind of order 1, $Y_1(x)$ ($x > 0$).
#[inline]
pub fn y1<F: Float>(x: F) -> F {
    F::from_f64(y1_f64(x.to_f64()))
}

/// Bessel function of the second kind of integer order $n$, $Y_n(x)$ ($x > 0$).
#[inline]
pub fn yn<F: Float>(n: i32, x: F) -> F {
    F::from_f64(yn_f64(n, x.to_f64()))
}

/// Modified Bessel function of the first kind of order 0, $I_0(x)$.
#[inline]
pub fn i0<F: Float>(x: F) -> F {
    F::from_f64(i0_f64(x.to_f64()))
}

/// Modified Bessel function of the first kind of order 1, $I_1(x)$.
#[inline]
pub fn i1<F: Float>(x: F) -> F {
    F::from_f64(i1_f64(x.to_f64()))
}

/// Modified Bessel function of the first kind of integer order $n$, $I_n(x)$.
#[inline]
#[doc(alias = "in")]
#[doc(alias = "cyl_bessel_i")]
pub fn i_n<F: Float>(n: i32, x: F) -> F {
    F::from_f64(i_n_f64(n, x.to_f64()))
}

/// Modified Bessel function of the second kind of order 0, $K_0(x)$ ($x > 0$).
#[inline]
pub fn k0<F: Float>(x: F) -> F {
    F::from_f64(k0_f64(x.to_f64()))
}

/// Modified Bessel function of the second kind of order 1, $K_1(x)$ ($x > 0$).
#[inline]
pub fn k1<F: Float>(x: F) -> F {
    F::from_f64(k1_f64(x.to_f64()))
}

/// Modified Bessel function of the second kind of integer order $n$, $K_n(x)$ ($x > 0$).
#[inline]
pub fn kn<F: Float>(n: i32, x: F) -> F {
    F::from_f64(kn_f64(n, x.to_f64()))
}

/// Exponentially scaled modified Bessel function of the first kind, $e^{-|x|} I_0(x)$.
#[inline]
pub fn i0e<F: Float>(x: F) -> F {
    F::from_f64(i0e_f64(x.to_f64()))
}

/// Exponentially scaled modified Bessel function of the first kind, $e^{-|x|} I_1(x)$.
#[inline]
pub fn i1e<F: Float>(x: F) -> F {
    F::from_f64(i1e_f64(x.to_f64()))
}

/// Exponentially scaled modified Bessel function of the second kind, $e^{x} K_0(x)$ ($x > 0$).
#[inline]
pub fn k0e<F: Float>(x: F) -> F {
    F::from_f64(k0e_f64(x.to_f64()))
}

/// Exponentially scaled modified Bessel function of the second kind, $e^{x} K_1(x)$ ($x > 0$).
#[inline]
pub fn k1e<F: Float>(x: F) -> F {
    F::from_f64(k1e_f64(x.to_f64()))
}

//! Compensated polynomial evaluation and closed-form real root solvers.
//!
//! Polynomial slices use **ascending power order** `[c0, c1, ..., cn]`,
//! representing `c0 + c1*x + ... + cn*x^n` (consistent with Taylor series and
//! SPICE `POLY` sources).
//!
//! By contrast, the closed-form solvers [`quadratic_roots`] and [`cubic_roots`]
//! take explicit scalar coefficients in standard descending textbook order
//! (`a*x^2 + b*x + c = 0` and `a*x^3 + b*x^2 + c*x + d = 0`).

use crate::compensated::{DoubleDouble, two_prod, two_sum};
use crate::scaled::{decompose, scale_pow2};
use crate::{Float, Scaled, Zero};

/// Real roots of a polynomial of degree at most 3, ordered ascending.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RealRoots<F> {
    /// No distinct finite real roots (or degenerate/non-finite coefficients).
    None,
    /// One real root.
    One(F),
    /// Two real roots in ascending order (`r0 <= r1`).
    Two(F, F),
    /// Three real roots in ascending order (`r0 <= r1 <= r2`).
    Three(F, F, F),
}

impl<F> RealRoots<F> {
    /// Number of real roots stored.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        match self {
            Self::None => 0,
            Self::One(_) => 1,
            Self::Two(_, _) => 2,
            Self::Three(_, _, _) => 3,
        }
    }

    /// Whether no real roots were found.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<F: Copy> RealRoots<F> {
    /// Iterate over the roots in ascending order without allocating.
    #[inline]
    pub fn iter(&self) -> RealRootsIter<F> {
        (*self).into_iter()
    }
}

/// Zero-allocation iterator over [`RealRoots`].
#[derive(Clone, Debug)]
pub struct RealRootsIter<F> {
    items: [Option<F>; 3],
    front: usize,
    back: usize,
}

impl<F> Iterator for RealRootsIter<F> {
    type Item = F;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }

        let item = self.items[self.front].take();
        self.front += 1;

        item
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.back - self.front;
        (remaining, Some(remaining))
    }
}

impl<F> DoubleEndedIterator for RealRootsIter<F> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }

        self.back -= 1;
        self.items[self.back].take()
    }
}

impl<F> ExactSizeIterator for RealRootsIter<F> {}
impl<F> core::iter::FusedIterator for RealRootsIter<F> {}

impl<F> IntoIterator for RealRoots<F> {
    type Item = F;
    type IntoIter = RealRootsIter<F>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        match self {
            Self::None => RealRootsIter {
                items: [None, None, None],
                front: 0,
                back: 0,
            },
            Self::One(a) => RealRootsIter {
                items: [Some(a), None, None],
                front: 0,
                back: 1,
            },
            Self::Two(a, b) => RealRootsIter {
                items: [Some(a), Some(b), None],
                front: 0,
                back: 2,
            },
            Self::Three(a, b, c) => RealRootsIter {
                items: [Some(a), Some(b), Some(c)],
                front: 0,
                back: 3,
            },
        }
    }
}

impl<F: Copy> IntoIterator for &RealRoots<F> {
    type Item = F;
    type IntoIter = RealRootsIter<F>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        (*self).into_iter()
    }
}

/// Evaluate `coeffs[0] + coeffs[1]*x + ... + coeffs[n]*x^n` using Horner's
/// scheme with fused multiply-add.
///
/// Returns `0.0` on an empty coefficient slice.
#[inline]
#[must_use]
pub fn horner<F: Float>(coeffs: &[F], x: F) -> F {
    let mut iter = coeffs.iter().rev();
    let Some(&first) = iter.next() else {
        return F::ZERO;
    };

    let mut acc = first;

    for &c in iter {
        acc = acc.mul_add(x, c);
    }

    acc
}

/// Evaluate `p(x)` and its first derivative `p'(x)` simultaneously using
/// Horner's scheme on ascending-power coefficients `[c0, c1, ..., cn]`.
///
/// Returns `(0.0, 0.0)` on an empty slice and `(c0, 0.0)` on a constant slice.
#[inline]
#[must_use]
pub fn horner_with_deriv<F: Float>(coeffs: &[F], x: F) -> (F, F) {
    let mut iter = coeffs.iter().rev();
    let Some(&first) = iter.next() else {
        return (F::ZERO, F::ZERO);
    };

    let mut val = first;
    let mut deriv = F::ZERO;

    for &c in iter {
        deriv = deriv.mul_add(x, val);
        val = val.mul_add(x, c);
    }

    (val, deriv)
}

/// Evaluate `coeffs[0] + coeffs[1]*x + ... + coeffs[n]*x^n` with the
/// Graillat–Langlois–Louvet compensated Horner algorithm (`CompHorner`).
///
/// Uses [`two_prod`] and [`two_sum`] to track rounding residuals across every
/// step, achieving double-working-precision effective accuracy on
/// ill-conditioned polynomials such as `(x - 1)^n` near `x = 1`.
///
/// Returns `0.0` on an empty coefficient slice.
#[inline]
#[must_use]
pub fn compensated_horner<F: Float>(coeffs: &[F], x: F) -> F {
    let mut iter = coeffs.iter().rev();
    let Some(&first) = iter.next() else {
        return F::ZERO;
    };

    let mut s = first;
    let mut c = F::ZERO;

    for &a in iter {
        let (p, pi) = two_prod(s, x);
        let (s_next, sigma) = two_sum(p, a);
        s = s_next;
        c = c.mul_add(x, pi + sigma);
    }

    if s.is_finite() { s + c } else { s }
}

fn canonical_zero<F: Float>(x: F) -> F {
    if x == F::ZERO { F::ZERO } else { x }
}

fn collect_sorted_roots<F: Float>(raw: &[F]) -> RealRoots<F> {
    let mut buf = [F::ZERO; 3];
    let mut len = 0usize;

    for &r in raw {
        if !r.is_finite() {
            continue;
        }

        let r = canonical_zero(r);
        let mut pos = len;

        while pos > 0 && buf[pos - 1] > r {
            pos -= 1;
        }

        if (pos > 0 && buf[pos - 1] == r) || (pos < len && buf[pos] == r) {
            continue;
        }

        if len < 3 {
            let mut k = len;

            while k > pos {
                buf[k] = buf[k - 1];
                k -= 1;
            }

            buf[pos] = r;
            len += 1;
        }
    }

    match len {
        0 => RealRoots::None,
        1 => RealRoots::One(buf[0]),
        2 => RealRoots::Two(buf[0], buf[1]),
        _ => RealRoots::Three(buf[0], buf[1], buf[2]),
    }
}

/// Solve `a*x^2 + b*x + c = 0` for its distinct finite real roots in ascending
/// order.
///
/// Handles degenerate linear equations (`a == 0`), rejects non-finite or
/// identically-zero (`a == b == c == 0`) inputs by returning [`RealRoots::None`],
/// scales coefficients by exact powers of two to avoid overflow/underflow,
/// computes the discriminant `b^2 - 4*a*c` with error-free products
/// ([`two_prod`] / [`DoubleDouble`]), and applies the Citardauq formula to
/// avoid subtractive cancellation.
#[must_use]
pub fn quadratic_roots<F: Float>(a: F, b: F, c: F) -> RealRoots<F> {
    if !a.is_finite() || !b.is_finite() || !c.is_finite() {
        return RealRoots::None;
    }

    if a == F::ZERO {
        if b == F::ZERO {
            return RealRoots::None;
        }

        let root = Scaled::new(-c).ratio(Scaled::new(b));
        return collect_sorted_roots(&[root]);
    }

    if c == F::ZERO {
        if b == F::ZERO {
            return RealRoots::One(F::ZERO);
        }

        let other = Scaled::new(-b).ratio(Scaled::new(a));
        return collect_sorted_roots(&[F::ZERO, other]);
    }

    let a64 = a.to_f64();
    let b64 = b.to_f64();
    let c64 = c.to_f64();

    // Scale x = 2^s * u and divide by 2^ec so |a_tilde| in [0.5, 2] and |c_tilde| in [1, 2).
    let (_, ea) = decompose(a64);
    let (_, ec) = decompose(c64);
    let s = (ec - ea).div_euclid(2);

    let at = scale_pow2(a64, 2 * s - ec);
    let ct = scale_pow2(c64, -ec);
    let b_scaled = Scaled::new(b64).shifted(s - ec);
    let (_, eb) = b_scaled.into_parts();

    // When |b_tilde| >= 2^400, 4*at*ct / b_tilde^2 < 2^-796 is negligible even
    // at 500+ bits of precision, so b_tilde^2 - 4*at*ct = b_tilde^2 identically.
    if !b_scaled.is_zero() && eb > 400 {
        let r1 = Scaled::new(-b).ratio(Scaled::new(a));
        let r2 = Scaled::new(-c).ratio(Scaled::new(b));

        return collect_sorted_roots(&[r1, r2]);
    }

    let bt = b_scaled.rounded();
    let (bb_hi, bb_lo) = two_prod(bt, bt);
    // |at| <= 2, so 4.0 * at is an exact exponent increment with zero rounding error.
    let (ac_hi, ac_lo) = two_prod(4.0 * at, ct);
    let disc = DoubleDouble::new(bb_hi, bb_lo) - DoubleDouble::new(ac_hi, ac_lo);

    if disc < DoubleDouble::ZERO {
        return RealRoots::None;
    }

    if disc.is_zero() {
        let u = -(DoubleDouble::from(bt) / DoubleDouble::from(2.0 * at));
        let r = F::from_f64(scale_pow2(u.rounded(), s));

        return collect_sorted_roots(&[r]);
    }

    let sqrt_d = disc.sqrt();
    let b_dd = DoubleDouble::from(bt);
    let q = if bt >= 0.0 {
        -(b_dd + sqrt_d).halved()
    } else {
        -(b_dd - sqrt_d).halved()
    };

    let u1 = (q / DoubleDouble::from(at)).rounded();
    let u2 = (DoubleDouble::from(ct) / q).rounded();
    let r1 = F::from_f64(scale_pow2(u1, s));
    let r2 = F::from_f64(scale_pow2(u2, s));

    collect_sorted_roots(&[r1, r2])
}

fn polish_monic_cubic(coeffs: &[f64; 4], mut u: f64) -> f64 {
    for _ in 0..3 {
        let (_, deriv) = horner_with_deriv(coeffs, u);
        let val = compensated_horner(coeffs, u);

        if val == 0.0 || !val.is_finite() || deriv == 0.0 || !deriv.is_finite() {
            break;
        }

        let step = val / deriv;

        if !step.is_finite() || step == 0.0 {
            break;
        }

        let next = u - step;

        if next == u {
            break;
        }

        if compensated_horner(coeffs, next).abs() <= val.abs() {
            u = next;
        } else {
            break;
        }
    }

    u
}

/// Solve `a*x^3 + b*x^2 + c*x + d = 0` for its distinct finite real roots in
/// ascending order.
///
/// Handles degenerate quadratic/linear equations (`a == 0`), rejects non-finite
/// coefficients cleanly, scales the variable by an exact power of two so
/// depressed-cubic intermediates never overflow or underflow, uses Viète's
/// trigonometric formula (3 real roots) or Cardano's formula (1 real root) with
/// well-conditioned deflation into [`quadratic_roots`], and polishes each root
/// with Newton steps via [`horner_with_deriv`] and [`compensated_horner`].
#[must_use]
pub fn cubic_roots<F: Float>(a: F, b: F, c: F, d: F) -> RealRoots<F> {
    if !a.is_finite() || !b.is_finite() || !c.is_finite() || !d.is_finite() {
        return RealRoots::None;
    }

    if a == F::ZERO {
        return quadratic_roots(b, c, d);
    }

    if d == F::ZERO {
        let mut raw = [F::ZERO; 3];
        let mut count = 1usize;

        for r in quadratic_roots(a, b, c) {
            raw[count] = r;
            count += 1;
        }

        return collect_sorted_roots(&raw[..count]);
    }

    let a64 = a.to_f64();
    let b64 = b.to_f64();
    let c64 = c.to_f64();
    let d64 = d.to_f64();

    // Scale x = 2^s * u so the monic cubic u^3 + B*u^2 + C*u + D = 0 has
    // |B|, |C|, |D| <= 16 and at least one coefficient of order 1.
    let (_, ea) = decompose(a64);
    let sb = if b64 == 0.0 {
        i32::MIN
    } else {
        decompose(b64).1 - ea
    };
    let sc = if c64 == 0.0 {
        i32::MIN
    } else {
        (decompose(c64).1 - ea).div_euclid(2)
    };
    let sd = (decompose(d64).1 - ea).div_euclid(3);
    let s = sb.max(sc).max(sd);

    let sa = Scaled::new(a64);
    let b_monic = (Scaled::new(b64) / sa).shifted(-s).rounded();
    let c_monic = (Scaled::new(c64) / sa).shifted(-2 * s).rounded();
    let d_scaled = (Scaled::new(d64) / sa).shifted(-3 * s);
    let d_monic = d_scaled.rounded();
    let coeffs = [d_monic, c_monic, b_monic, 1.0];

    // Depress u = t - B/3 in DoubleDouble precision to preserve accuracy near
    // multiple roots.
    let b_dd = DoubleDouble::from(b_monic);
    let c_dd = DoubleDouble::from(c_monic);
    let d_dd = DoubleDouble::from(d_monic);
    let third = DoubleDouble::from(1.0) / DoubleDouble::from(3.0);
    let beta = b_dd * third;
    let beta_sq = beta * beta;
    let p_dd = c_dd - DoubleDouble::from(3.0) * beta_sq;
    let q_dd = DoubleDouble::from(2.0) * beta_sq * beta - beta * c_dd + d_dd;

    let half_q = q_dd.halved();
    let third_p = p_dd * third;
    let disc = half_q * half_q + third_p * third_p * third_p;

    let u0 = if disc < DoubleDouble::ZERO {
        // Three real roots: pick the Viète root on the same side as -B/3 to
        // eliminate cancellation in t - B/3.
        let r = (-third_p).sqrt();
        let denom = r * r * r;
        let cos_arg = ((-half_q) / denom).rounded().clamp(-1.0, 1.0);
        let theta = crate::Elementary::acos(cos_arg) / 3.0;
        let angle = if b_monic <= 0.0 {
            theta
        } else {
            theta + core::f64::consts::TAU / 3.0
        };

        2.0 * r.rounded() * crate::Elementary::cos(angle) - beta.rounded()
    } else if disc.is_zero() {
        if p_dd.is_zero() && q_dd.is_zero() {
            -beta.rounded()
        } else {
            // Simple root 3*q/p - B/3; deflation recovers the double root cleanly.
            (DoubleDouble::from(3.0) * q_dd / p_dd - beta).rounded()
        }
    } else {
        // One real root: Cardano with sign choice avoiding cancellation in -q/2 +/- sqrt(disc).
        let sqrt_d = disc.sqrt();
        let w = if half_q >= DoubleDouble::ZERO {
            -(half_q + sqrt_d)
        } else {
            sqrt_d - half_q
        };
        let r = crate::Elementary::cbrt(w.rounded());
        let t = if r == 0.0 {
            0.0
        } else {
            r - third_p.rounded() / r
        };

        t - beta.rounded()
    };

    let u0 = polish_monic_cubic(&coeffs, u0);

    // Deflate u^3 + B*u^2 + C*u + D = (u - u0) * (u^2 + b2*u + c2), selecting
    // the better-conditioned formula for b2 and c2.
    let (b2, c2) = if u0 == 0.0 {
        (b_monic, c_monic)
    } else {
        let c2_back = if d_monic == 0.0 && !d_scaled.is_zero() {
            (-d_scaled / Scaled::new(u0)).rounded()
        } else {
            -d_monic / u0
        };

        let fwd_err = b_monic.abs() + u0.abs();
        let back_err = (c2_back.abs() + c_monic.abs()) / u0.abs();
        let b2 = if back_err < fwd_err {
            (c2_back - c_monic) / u0
        } else {
            b_monic + u0
        };

        (b2, c2_back)
    };

    let mut raw = [F::ZERO; 3];
    let mut count = 0usize;

    raw[count] = F::from_f64(scale_pow2(u0, s));
    count += 1;

    for u_rem in quadratic_roots(1.0_f64, b2, c2) {
        let u_polished = polish_monic_cubic(&coeffs, u_rem);
        raw[count] = F::from_f64(scale_pow2(u_polished, s));
        count += 1;
    }

    collect_sorted_roots(&raw[..count])
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(not(feature = "std"))]
    use std::vec::Vec;

    #[test]
    fn horner_and_derivative_handle_empty_constant_and_general_polynomials() {
        assert_eq!(horner::<f64>(&[], 3.0), 0.0);
        assert_eq!(horner_with_deriv::<f64>(&[], 3.0), (0.0, 0.0));
        assert_eq!(compensated_horner::<f64>(&[], 3.0), 0.0);

        assert_eq!(horner(&[7.0_f64], 3.0), 7.0);
        assert_eq!(horner_with_deriv(&[7.0_f64], 3.0), (7.0, 0.0));
        assert_eq!(compensated_horner(&[7.0_f64], 3.0), 7.0);

        // p(x) = 2 - 3x + 5x^2 - x^3; p(2) = 2 - 6 + 20 - 8 = 8; p'(2) = -3 + 20 - 12 = 5
        let coeffs = [2.0_f64, -3.0, 5.0, -1.0];
        assert_eq!(horner(&coeffs, 2.0), 8.0);
        assert_eq!(horner_with_deriv(&coeffs, 2.0), (8.0, 5.0));
        assert_eq!(compensated_horner(&coeffs, 2.0), 8.0);

        let coeffs32 = [2.0_f32, -3.0, 5.0, -1.0];
        assert_eq!(horner(&coeffs32, 2.0), 8.0);
        assert_eq!(horner_with_deriv(&coeffs32, 2.0), (8.0, 5.0));
        assert_eq!(compensated_horner(&coeffs32, 2.0), 8.0);
    }

    #[test]
    fn compensated_horner_preserves_precision_on_ill_conditioned_polynomial() {
        // (x - 1)^5 = -1 + 5x - 10x^2 + 10x^3 - 5x^4 + x^5
        // At x = 1.001, dx = x - 1.0 is exact by Sterbenz's lemma; the condition
        // number is ~32 / 1e-15 = 3.2e16 > 1/eps so standard Horner loses all
        // significant digits while CompHorner retains full f64 precision.
        let coeffs = [-1.0_f64, 5.0, -10.0, 10.0, -5.0, 1.0];
        let x = 1.001_f64;
        let dx = x - 1.0;
        let exact = dx.powi(5);

        let naive = horner(&coeffs, x);
        let comp = compensated_horner(&coeffs, x);

        assert!((naive - exact).abs() > 0.1 * exact);
        assert!((comp - exact).abs() <= 16.0 * exact * f64::EPSILON);

        // Also test f32 on (x - 1)^4 at x = 1.01 (condition number ~1.6e9 > 1/eps_f32).
        let c32 = [1.0_f32, -4.0, 6.0, -4.0, 1.0];
        let x32 = 1.01_f32;
        let exact32 = (x32 - 1.0_f32).powi(4);

        let naive32 = horner(&c32, x32);
        let comp32 = compensated_horner(&c32, x32);

        assert!((naive32 - exact32).abs() > 0.1 * exact32);
        assert!((comp32 - exact32).abs() <= 32.0 * exact32 * f32::EPSILON);
    }

    #[test]
    fn quadratic_roots_handles_cancellation_degeneracy_and_extreme_scales() {
        // Classic roots: (x - 1)(x - 3) = x^2 - 4x + 3
        assert_eq!(
            quadratic_roots(1.0_f64, -4.0, 3.0),
            RealRoots::Two(1.0, 3.0)
        );
        // Double root: (x - 2)^2 = x^2 - 4x + 4
        assert_eq!(quadratic_roots(1.0_f64, -4.0, 4.0), RealRoots::One(2.0));
        // No real roots: x^2 + 1
        assert_eq!(quadratic_roots(1.0_f64, 0.0, 1.0), RealRoots::None);

        // Degenerate linear and zero polynomials
        assert_eq!(quadratic_roots(0.0_f64, 2.0, -6.0), RealRoots::One(3.0));
        assert_eq!(quadratic_roots(0.0_f64, 0.0, 5.0), RealRoots::None);
        assert_eq!(quadratic_roots(0.0_f64, 0.0, 0.0), RealRoots::None);
        assert_eq!(quadratic_roots(f64::NAN, 1.0, 1.0), RealRoots::None);
        assert_eq!(quadratic_roots(1.0, f64::INFINITY, 1.0), RealRoots::None);

        // Extreme cancellation: x^2 - 1e8*x + 1 = 0 -> smaller root ~ 1e-8.
        let RealRoots::Two(r1, r2) = quadratic_roots(1.0_f64, -1e8, 1.0) else {
            panic!("expected two roots");
        };

        assert!((r1 - 1e-8).abs() <= 1e-23);
        assert!((r2 - 1e8).abs() <= 1e-7);

        // Kahan's near-double-root discriminant cancellation test:
        // a*x^2 - (a + c)*x + c = (x - 1)(a*x - c) has exact discriminant (c - a)^2 = 7.5625,
        // while b^2 ~ 3.6e16 has ULP = 8.0 so naive b^2 - 4*a*c loses all precision.
        let a = 94_906_265.625_f64;
        let b = -189_812_534.0_f64;
        let c = 94_906_268.375_f64;

        assert_eq!(b * b - 4.0 * a * c, 0.0); // naive discriminant completely vanishes

        let RealRoots::Two(lo, hi) = quadratic_roots(a, b, c) else {
            panic!("expected two distinct roots");
        };

        assert!((lo - 1.0).abs() <= 2.0 * f64::EPSILON);
        assert!((hi - c / a).abs() <= 2.0 * f64::EPSILON);

        // Extreme coefficient scaling (would overflow/underflow naive b^2 - 4ac):
        assert_eq!(
            quadratic_roots(1e200_f64, -4e200, 3e200),
            RealRoots::Two(1.0, 3.0)
        );
        assert_eq!(
            quadratic_roots(1e-200_f64, -4e-200, 3e-200),
            RealRoots::Two(1.0, 3.0)
        );

        // Extreme root separation where |b_tilde| >> 2^400:
        let RealRoots::Two(small, large) = quadratic_roots(1e-200_f64, -1.0, 1e-200) else {
            panic!("expected two roots");
        };

        assert!((small - 1e-200).abs() <= 1e-215);
        assert!((large - 1e200).abs() <= 1e185);
    }

    #[test]
    fn cubic_roots_handles_one_two_three_roots_extreme_scales_and_separation() {
        // Three distinct real roots: (x + 2)(x - 1)(x - 5) = x^3 - 4x^2 - 7x + 10
        let roots = cubic_roots(1.0_f64, -4.0, -7.0, 10.0);
        let v: Vec<f64> = roots.into_iter().collect();

        assert_eq!(roots.len(), 3);
        assert!((v[0] - (-2.0)).abs() <= 1e-14);
        assert!((v[1] - 1.0).abs() <= 1e-14);
        assert!((v[2] - 5.0).abs() <= 1e-14);

        // Single real root: (x - 3)(x^2 + 1) = x^3 - 3x^2 + x - 3
        let RealRoots::One(r) = cubic_roots(1.0_f64, -3.0, 1.0, -3.0) else {
            panic!("expected one root");
        };

        assert!((r - 3.0).abs() <= 1e-14);

        // Double + simple root: (x - 1)^2 (x - 4) = x^3 - 6x^2 + 9x - 4
        let RealRoots::Two(a, b) = cubic_roots(1.0_f64, -6.0, 9.0, -4.0) else {
            panic!("expected two distinct roots");
        };

        assert!((a - 1.0).abs() <= 1e-14);
        assert!((b - 4.0).abs() <= 1e-14);

        // Triple root: (x - 2)^3 = x^3 - 6x^2 + 12x - 8
        let RealRoots::One(r) = cubic_roots(1.0_f64, -6.0, 12.0, -8.0) else {
            panic!("expected one triple root");
        };

        assert!((r - 2.0).abs() <= 1e-14);

        // Widely separated roots: (x - 1e10)(x - 1)(x - 2)
        // = x^3 - (1e10 + 3)x^2 + (3e10 + 2)x - 2e10
        let RealRoots::Three(r0, r1, r2) = cubic_roots(1.0_f64, -(1e10 + 3.0), 3e10 + 2.0, -2e10)
        else {
            panic!("expected three separated roots");
        };

        assert!((r0 - 1.0).abs() <= 1e-12, "r0 = {r0}");
        assert!((r1 - 2.0).abs() <= 1e-12, "r1 = {r1}");
        assert!((r2 - 1e10).abs() <= 1e-4, "r2 = {r2}");

        // Extreme scaling (1e250 and 1e-250)
        let RealRoots::Three(a, b, c) = cubic_roots(1e250_f64, -4e250, -7e250, 10e250) else {
            panic!("expected three scaled roots");
        };

        assert!((a - (-2.0)).abs() <= 1e-14);
        assert!((b - 1.0).abs() <= 1e-14);
        assert!((c - 5.0).abs() <= 1e-14);

        let RealRoots::Three(a, b, c) = cubic_roots(1e-250_f64, -4e-250, -7e-250, 10e-250) else {
            panic!("expected three small-scaled roots");
        };

        assert!((a - (-2.0)).abs() <= 1e-14);
        assert!((b - 1.0).abs() <= 1e-14);
        assert!((c - 5.0).abs() <= 1e-14);

        // Degenerate cubic -> quadratic, zero root, and non-finite rejection
        assert_eq!(
            cubic_roots(0.0_f64, 1.0, -4.0, 3.0),
            RealRoots::Two(1.0, 3.0)
        );
        assert_eq!(
            cubic_roots(1.0_f64, -3.0, 2.0, 0.0),
            RealRoots::Three(0.0, 1.0, 2.0)
        );
        assert_eq!(cubic_roots(f64::NAN, 1.0, 2.0, 3.0), RealRoots::None);
        assert_eq!(cubic_roots(1.0, 2.0, f64::INFINITY, 3.0), RealRoots::None);

        // f32 precision check & iterator ergonomics
        let roots32 = cubic_roots(1.0_f32, -4.0, -7.0, 10.0);
        let rev: Vec<f32> = roots32.iter().rev().collect();

        assert_eq!(roots32.len(), 3);
        assert!(!roots32.is_empty());
        assert!((rev[0] - 5.0).abs() <= 1e-6);
        assert!((rev[1] - 1.0).abs() <= 1e-6);
        assert!((rev[2] - (-2.0)).abs() <= 1e-6);
    }
}

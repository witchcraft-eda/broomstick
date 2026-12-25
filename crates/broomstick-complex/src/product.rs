//! Scaled and compensated complex multiplication and division.

use core::ops::{Div, Mul};

use broomstick_core::compensated::two_prod;
use broomstick_core::scaled::{product_sum, scale_pow2};

use super::{Complex, Coordinate, Float};

// For inputs within 10^±135, products and their rounding errors fit in
// normal f64 values (the smallest nonzero error is at least 2^-1002).
// The extended-exponent path handles larger ranges and non-finite inputs.
#[inline]
pub(super) fn fits_unscaled(values: [f64; 4]) -> bool {
    values
        .into_iter()
        .all(|v| v == 0.0 || (1e-135..=1e135).contains(&v.abs()))
}

#[inline]
fn compensated_product_sum(a: f64, b: f64, c: f64, d: f64) -> f64 {
    let (p, ep) = two_prod(a, b);
    let (q, eq) = two_prod(c, d);

    (p + q) + (ep + eq)
}

// Non-finite complex multiplication preserving axis multipliers and C99 Annex G
// infinities without introducing spurious `0 * inf` NaNs.
#[cold]
fn multiply_non_finite(a: f64, b: f64, c: f64, d: f64) -> [f64; 2] {
    if d == 0.0 && c.is_finite() && c != 0.0 && !a.is_nan() && !b.is_nan() {
        let im = if b == 0.0 {
            b * c + 0.0_f64.copysign(a) * d
        } else {
            b * c
        };
        return [a * c, im];
    }

    if b == 0.0 && a.is_finite() && a != 0.0 && !c.is_nan() && !d.is_nan() {
        let im = if d == 0.0 {
            0.0_f64.copysign(a) * d + b * 0.0_f64.copysign(c)
        } else {
            a * d
        };
        return [a * c, im];
    }

    if c == 0.0 && d.is_finite() && d != 0.0 && !a.is_nan() && !b.is_nan() {
        let re = if b == 0.0 {
            0.0_f64.copysign(a) * c - b * d
        } else {
            -(b * d)
        };
        return [re, a * d];
    }

    if a == 0.0 && b.is_finite() && b != 0.0 && !c.is_nan() && !d.is_nan() {
        let re = if d == 0.0 {
            a * 0.0_f64.copysign(c) - b * d
        } else {
            -(b * d)
        };
        return [re, b * c];
    }

    let re = a * c - b * d;
    let im = a * d + b * c;

    if re.is_nan() && im.is_nan() {
        let lhs_inf = a.is_infinite() || b.is_infinite();
        let rhs_inf = c.is_infinite() || d.is_infinite();
        let lhs_nonzero = a != 0.0 || b != 0.0;
        let rhs_nonzero = c != 0.0 || d != 0.0;

        if (lhs_inf && rhs_nonzero) || (rhs_inf && lhs_nonzero) {
            let box_inf = |x: f64, y: f64| {
                if x.is_infinite() || y.is_infinite() {
                    (
                        if x.is_infinite() { x.signum() } else { 0.0 },
                        if y.is_infinite() { y.signum() } else { 0.0 },
                    )
                } else {
                    (
                        if x.is_nan() { 0.0 } else { x },
                        if y.is_nan() { 0.0 } else { y },
                    )
                }
            };

            let (ua, ub) = box_inf(a, b);
            let (vc, vd) = box_inf(c, d);

            return [
                f64::INFINITY * (ua * vc - ub * vd),
                f64::INFINITY * (ua * vd + ub * vc),
            ];
        }
    }

    [re, im]
}

// An infinite numerator divided by a finite nonzero denominator remains infinite.
#[cold]
fn divide_infinite(a: f64, b: f64, c: f64, d: f64) -> [f64; 2] {
    let direction = |x: f64| if x.is_infinite() { x.signum() } else { 0.0 };
    let (u, v) = (direction(a), direction(b));

    [
        f64::INFINITY * (u * c + v * d),
        f64::INFINITY * (v * c - u * d),
    ]
}

// A finite numerator divided by an infinite denominator has zero magnitude.
// Retain the signs from multiplication by the conjugate, even on the axes.
fn divide_by_infinite(a: f64, b: f64, c: f64, d: f64) -> [f64; 2] {
    if b == 0.0 {
        return [a * 0.0_f64.copysign(c), a * 0.0_f64.copysign(-d)];
    }

    if a == 0.0 {
        return [b * 0.0_f64.copysign(d), b * 0.0_f64.copysign(c)];
    }

    // Keep only the infinite components of the denominator's direction.
    let direction = |x: f64| if x.is_infinite() { x.signum() } else { 0.0 };
    let (u, v) = (direction(c), direction(d));

    [
        0.0_f64.copysign(a * u + b * v),
        0.0_f64.copysign(b * u - a * v),
    ]
}

impl<Q, R> Mul<Complex<R>> for Complex<Q>
where
    Q: Coordinate + Mul<R>,
    R: Coordinate<Repr = Q::Repr>,
    Q::Output: Coordinate<Repr = Q::Repr>,
{
    type Output = Complex<Q::Output>;

    fn mul(self, rhs: Complex<R>) -> Self::Output {
        let [a, b] = self.into_parts().map(|v| v.into_scalar().to_f64());
        let [c, d] = rhs.into_parts().map(|v| v.into_scalar().to_f64());

        let product = if fits_unscaled([a, b, c, d]) {
            [
                compensated_product_sum(a, c, -b, d),
                compensated_product_sum(a, d, b, c),
            ]
        } else if [a, b, c, d].iter().all(|x| x.is_finite()) {
            let (re, e) = product_sum(a, c, -b, d);
            let (im, f) = product_sum(a, d, b, c);

            [scale_pow2(re, e), scale_pow2(im, f)]
        } else {
            multiply_non_finite(a, b, c, d)
        };

        Complex::from_cartesian(
            Q::Output::from_scalar(Q::Repr::from_f64(product[0])),
            Q::Output::from_scalar(Q::Repr::from_f64(product[1])),
        )
    }
}

impl<Q, R> Div<Complex<R>> for Complex<Q>
where
    Q: Coordinate + Div<R>,
    R: Coordinate<Repr = Q::Repr>,
    Q::Output: Coordinate<Repr = Q::Repr>,
{
    type Output = Complex<Q::Output>;

    fn div(self, rhs: Complex<R>) -> Self::Output {
        let [a, b] = self.into_parts().map(|v| v.into_scalar().to_f64());
        let [c, d] = rhs.into_parts().map(|v| v.into_scalar().to_f64());

        // On an axis, divide directly. Forming a*c and c² before dividing
        // rounds twice and can push a finite quotient past MAX.
        let values = if d == 0.0 && c != 0.0 && c.is_finite() {
            [a / c, b / c]
        } else if c == 0.0 && d != 0.0 && d.is_finite() {
            [b / d, -a / d]
        } else if fits_unscaled([a, b, c, d]) && (c != 0.0 || d != 0.0) {
            let denominator = compensated_product_sum(c, c, d, d);

            [
                compensated_product_sum(a, c, b, d) / denominator,
                compensated_product_sum(b, c, -a, d) / denominator,
            ]
        } else if [a, b, c, d].iter().all(|x| x.is_finite()) && (c != 0.0 || d != 0.0) {
            let (denominator, e) = product_sum(c, c, d, d);
            let (re, f) = product_sum(a, c, b, d);
            let (im, g) = product_sum(b, c, -a, d);

            [
                scale_pow2(re / denominator, f - e),
                scale_pow2(im / denominator, g - e),
            ]
        } else if a.is_finite() && b.is_finite() && (c.is_infinite() || d.is_infinite()) {
            divide_by_infinite(a, b, c, d)
        } else if (a.is_infinite() || b.is_infinite())
            && c.is_finite()
            && d.is_finite()
            && (c != 0.0 || d != 0.0)
        {
            divide_infinite(a, b, c, d)
        } else if c == 0.0 && d == 0.0 && (a != 0.0 || b != 0.0) && (!a.is_nan() || !b.is_nan()) {
            // C99 Annex G.5.1: nonzero finite or infinite divided by (±0, ±0) is a complex infinity.
            let scale = f64::INFINITY.copysign(c);
            [scale * a, scale * b]
        } else {
            let denominator = c * c + d * d;
            [(a * c + b * d) / denominator, (b * c - a * d) / denominator]
        };

        Complex::from_cartesian(
            Q::Output::from_scalar(Q::Repr::from_f64(values[0])),
            Q::Output::from_scalar(Q::Repr::from_f64(values[1])),
        )
    }
}

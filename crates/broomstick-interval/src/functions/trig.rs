use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{One, Signed, Zero};

use super::constants::{atan_half, fixed_scale, pi, small_threshold};
use super::{
    RatBounds, div_by_pos, enclose_fixed, fixed, fixed_mul, log2_exponent, pick, round_bound,
    scale_bounds, sub_bounds,
};
use crate::EnclosureError;
use crate::kernel::{self as k, Rational};

fn taylor(range: &RatBounds, cosine: bool) -> RatBounds {
    let magnitude = range.0.abs().max(range.1.abs());

    if magnitude < *small_threshold() {
        if cosine {
            return (
                k::integer(1) - &magnitude * &magnitude / k::integer(2),
                k::integer(1),
            );
        }

        // On this small domain, sin is increasing and x-x³/6 <= sin(x)
        // <= x for positive x, with reversed inequalities for negative x.
        // Relative bounds preserve useful subnormal results without a fixed
        // absolute polynomial error overwhelming the input.
        let endpoint = |x: &Rational, up: bool| {
            if x.is_negative() == up {
                x - x * x * x / k::integer(6)
            } else {
                x.clone()
            }
        };

        return (endpoint(&range.0, false), endpoint(&range.1, true));
    }

    let scale_cache = fixed_scale();
    let scale = &*scale_cache;
    let x = (fixed(&range.0, scale).0, fixed(&range.1, scale).1);
    let x2 = fixed_mul(&x, &x, scale);
    let mut term = if cosine {
        (scale.clone(), scale.clone())
    } else {
        x
    };
    let mut sum = term.clone();

    // For |x| <= 13, the Lagrange remainder after degree >= 254 is
    // <= 13^255/255! < 2^-192. Every polynomial operation is also enclosed.
    for j in 1..128i64 {
        let product = fixed_mul(&term, &x2, scale);
        let denominator = BigInt::from(if cosine {
            (2 * j - 1) * (2 * j)
        } else {
            (2 * j) * (2 * j + 1)
        });

        term = (
            (-product.1).div_floor(&denominator),
            (-product.0).div_ceil(&denominator),
        );
        sum.0 += &term.0;
        sum.1 += &term.1;
    }

    enclose_fixed(sum, scale)
}

pub(crate) fn trig<F: k::Binary>(bounds: Option<(F, F)>, cosine: bool) -> Option<(F, F)> {
    bounds.map(|(a, b)| {
        let unit = k::round::<F>(&k::integer(1), false);
        let entire = || (k::negate(unit), unit);

        if !k::is_finite(a) || !k::is_finite(b) {
            return entire();
        }

        let (a, b) = (k::rational(a), k::rational(b));
        let pi_cache = pi();
        let pi_bounds = &*pi_cache;

        if &b - &a >= &pi_bounds.0 * k::integer(2) {
            return entire();
        }

        let pm = (&pi_bounds.0 + &pi_bounds.1) / k::integer(2);

        // Center the reduced lower endpoint around zero. Moving a tiny
        // negative angle up to 2π would lose its relative precision in the
        // fixed-point Taylor series and bypass the small-angle bounds.
        let turns = (&a + &pm) / (pm * k::integer(2));
        let turns = turns.numer().div_floor(turns.denom());
        let multiplier = Rational::from_integer(turns * 2);
        let shifts = scale_bounds(&multiplier, pi_bounds);

        let ar = sub_bounds(&a, &shifts);
        let br = sub_bounds(&b, &shifts);

        if ar.0 < -k::integer(13) || br.1 > k::integer(13) {
            return entire();
        }

        let (al, au) = taylor(&ar, cosine);
        let (bl, bu) = taylor(&br, cosine);
        let (mut lo, mut hi) = (al.min(bl), au.max(bu));

        for index in -2..=10i64 {
            if (index % 2 == 0) != cosine {
                continue;
            }

            let factor = k::integer(index) / k::integer(2);
            let (cl, cu) = scale_bounds(&factor, pi_bounds);

            if cu >= ar.0 && cl <= br.1 {
                let positive = if cosine {
                    index.rem_euclid(4) == 0
                } else {
                    index.rem_euclid(4) == 1
                };

                if positive {
                    hi = k::integer(1);
                } else {
                    lo = k::integer(-1);
                }
            }
        }

        lo = lo.max(k::integer(-1));
        hi = hi.min(k::integer(1));

        (k::round(&lo, false), k::round(&hi, true))
    })
}

pub(crate) fn tan<F: k::Binary>(bounds: Option<(F, F)>) -> Result<Option<(F, F)>, EnclosureError> {
    let Some((a, b)) = bounds else {
        return Ok(None);
    };

    if !k::is_finite(a) || !k::is_finite(b) {
        return Err(EnclosureError::OutsideDomain);
    }

    let (a, b) = (k::rational(a), k::rational(b));
    let pi_cache = pi();
    let pi_bounds = &*pi_cache;

    if &b - &a >= pi_bounds.0 {
        return Err(EnclosureError::OutsideDomain);
    }

    let pm = (&pi_bounds.0 + &pi_bounds.1) / k::integer(2);
    let half = Rational::new(BigInt::one(), BigInt::from(2));
    let shifted = &a / &pm + &half;
    let branch = shifted.numer().div_floor(shifted.denom());

    let left_pole = scale_bounds(&(Rational::from_integer(branch.clone()) - &half), pi_bounds);
    let right_pole = scale_bounds(&(Rational::from_integer(branch.clone()) + &half), pi_bounds);

    if a <= left_pole.1 || b >= right_pole.0 {
        return Err(EnclosureError::OutsideDomain);
    }

    let k_shift = scale_bounds(&Rational::from_integer(branch), pi_bounds);
    let ar = sub_bounds(&a, &k_shift);
    let br = sub_bounds(&b, &k_shift);

    let tan_at = |r: &RatBounds, up: bool| -> Result<F, EnclosureError> {
        let magnitude = r.0.abs().max(r.1.abs());

        // For 0 <= u < 2^-32, u <= tan(u) <= u + u^3/2 (reversed for u < 0).
        if magnitude < *small_threshold() {
            let x = pick(r, up);
            let val = if x.is_negative() != up {
                x + x * x * x / k::integer(2)
            } else {
                x.clone()
            };

            return Ok(k::round(&val, up));
        }

        let sin_bounds = taylor(r, false);
        let cos_bounds = taylor(r, true);

        if !cos_bounds.0.is_positive() {
            return Err(EnclosureError::OutsideDomain);
        }

        let val = div_by_pos(pick(&sin_bounds, up), &cos_bounds, up);

        Ok(k::round(&val, up))
    };

    Ok(Some((tan_at(&ar, false)?, tan_at(&br, true)?)))
}

fn atan_small(v: &Rational) -> RatBounds {
    if v.is_zero() {
        return (k::integer(0), k::integer(0));
    }

    if v.abs() < *small_threshold() {
        let v3 = v * v * v / k::integer(3);

        return if v.is_negative() {
            (v.clone(), v - v3)
        } else {
            (v - v3, v.clone())
        };
    }

    let scale_cache = fixed_scale();
    let scale = &*scale_cache;
    let vf = fixed(v, scale);
    let v2 = fixed_mul(&vf, &vf, scale);
    let mut power = vf;
    let mut sum = power.clone();

    // For |v| <= 1/4, the alternating tail after j = 49 is <= (1/4)^101 / 101 < 2^-208 << 2^-192.
    for j in 1..=49i64 {
        power = fixed_mul(&power, &v2, scale);
        let denom = BigInt::from(2 * j + 1);

        if j % 2 == 1 {
            sum.0 += (-&power.1).div_floor(&denom);
            sum.1 += (-&power.0).div_ceil(&denom);
        } else {
            sum.0 += power.0.div_floor(&denom);
            sum.1 += power.1.div_ceil(&denom);
        }
    }

    enclose_fixed(sum, scale)
}

fn atan_unit(u: &Rational) -> RatBounds {
    let quarter = Rational::new(BigInt::one(), BigInt::from(4));
    let half = Rational::new(BigInt::one(), BigInt::from(2));
    let three_quarters = Rational::new(BigInt::from(3), BigInt::from(4));

    if u <= &quarter {
        atan_small(u)
    } else if u <= &three_quarters {
        let v = (u - &half) / (k::integer(1) + u * &half);
        let ah = atan_half();
        let (c_lo, c_hi) = &*ah;
        let (t_lo, t_hi) = atan_small(&v);

        (c_lo + t_lo, c_hi + t_hi)
    } else {
        let v = (u - k::integer(1)) / (k::integer(1) + u);
        let pi_cache = pi();
        let (pl, pu) = &*pi_cache;
        let (t_lo, t_hi) = atan_small(&v);

        (pl / k::integer(4) + t_lo, pu / k::integer(4) + t_hi)
    }
}

fn atan_rat(rx: &Rational) -> RatBounds {
    if rx.is_zero() {
        return (k::integer(0), k::integer(0));
    }

    if rx.is_negative() {
        let (lo, hi) = atan_rat(&(-rx));
        return (-hi, -lo);
    }

    if *rx <= k::integer(1) {
        atan_unit(rx)
    } else {
        let pi_cache = pi();
        let (pl, pu) = &*pi_cache;
        let half_pi_lo = pl / k::integer(2);
        let half_pi_hi = pu / k::integer(2);
        let (u_lo, u_hi) = atan_unit(&rx.recip());

        (half_pi_lo - u_hi, half_pi_hi - u_lo)
    }
}

fn atan_point<F: k::Binary>(x: F, up: bool) -> F {
    if k::is_zero(x) {
        return k::zero();
    }

    if k::negative(x) {
        return k::negate(atan_point(k::abs_bits(x), !up));
    }

    let pi_cache = pi();
    let pi_bounds = &*pi_cache;

    if !k::is_finite(x) {
        return k::round(&(pick(pi_bounds, up) / k::integer(2)), up);
    }

    let e = log2_exponent(x);
    let rx = k::rational(x);

    if e >= 60 {
        let half_pi = pick(pi_bounds, up) / k::integer(2);
        let val = if up { half_pi } else { half_pi - rx.recip() };

        return k::round(&val, up);
    }

    if e < -32 {
        let val = if up {
            rx
        } else {
            &rx - &rx * &rx * &rx / k::integer(3)
        };

        return k::round(&val, up);
    }

    round_bound(&atan_rat(&rx), up)
}

pub(crate) fn atan<F: k::Binary>(bounds: Option<(F, F)>) -> Option<(F, F)> {
    bounds.map(|(a, b)| (atan_point(a, false), atan_point(b, true)))
}

pub(super) fn sqrt_rat(w: &Rational) -> RatBounds {
    if w.is_zero() {
        return (k::integer(0), k::integer(0));
    }

    let shift = 200usize;
    let num_shifted = w.numer().magnitude() << (2 * shift);
    let den = w.denom().magnitude();
    let (q_floor, rem) = num_shifted.div_rem(den);
    let s_lo = q_floor.sqrt();
    let exact = &s_lo * &s_lo == q_floor && rem.is_zero();
    let s_hi = if exact { s_lo.clone() } else { &s_lo + 1u32 };
    let scale = BigInt::one() << shift;

    (
        Rational::new(BigInt::from(s_lo), scale.clone()),
        Rational::new(BigInt::from(s_hi), scale),
    )
}

fn asin_point<F: k::Binary>(x: F, up: bool) -> F {
    if k::is_zero(x) {
        return k::zero();
    }

    if k::negative(x) {
        return k::negate(asin_point(k::abs_bits(x), !up));
    }

    if k::cmp(x, k::one()).is_eq() {
        return k::round(&(pick(&pi(), up) / k::integer(2)), up);
    }

    let e = log2_exponent(x);
    let rx = k::rational(x);

    if e < -32 {
        let val = if up {
            &rx + &rx * &rx * &rx / k::integer(4)
        } else {
            rx
        };

        return k::round(&val, up);
    }

    let w = k::integer(1) - &rx * &rx;
    let s = sqrt_rat(&w);
    let ratio = &rx / pick(&s, !up);

    round_bound(&atan_rat(&ratio), up)
}

pub(crate) fn asin<F: k::Binary>(bounds: Option<(F, F)>) -> Result<Option<(F, F)>, EnclosureError> {
    let Some((a, b)) = bounds else {
        return Ok(None);
    };

    let neg_one = k::negate(k::one());

    if k::cmp(a, neg_one).is_lt() || k::cmp(b, k::one()).is_gt() {
        return Err(EnclosureError::OutsideDomain);
    }

    Ok(Some((asin_point(a, false), asin_point(b, true))))
}

fn acos_point<F: k::Binary>(x: F, up: bool) -> F {
    if k::cmp(x, k::one()).is_eq() {
        return k::zero();
    }

    let pi_cache = pi();
    let pi_bounds = &*pi_cache;

    if k::is_zero(x) {
        return k::round(&(pick(pi_bounds, up) / k::integer(2)), up);
    }

    let neg_one = k::negate(k::one());

    if k::cmp(x, neg_one).is_eq() {
        return round_bound(pi_bounds, up);
    }

    let rx = k::rational(x);
    let w = k::integer(1) - &rx * &rx;
    let s = sqrt_rat(&w);

    let val = if !k::negative(x) {
        let ratio = pick(&s, up) / &rx;
        pick(&atan_rat(&ratio), up).clone()
    } else {
        let ax = -rx;
        let ratio = pick(&s, !up) / &ax;
        pick(pi_bounds, up) - pick(&atan_rat(&ratio), !up)
    };

    k::round(&val, up)
}

pub(crate) fn acos<F: k::Binary>(bounds: Option<(F, F)>) -> Result<Option<(F, F)>, EnclosureError> {
    let Some((a, b)) = bounds else {
        return Ok(None);
    };

    let neg_one = k::negate(k::one());

    if k::cmp(a, neg_one).is_lt() || k::cmp(b, k::one()).is_gt() {
        return Err(EnclosureError::OutsideDomain);
    }

    Ok(Some((acos_point(b, false), acos_point(a, true))))
}

fn atan2_point<F: k::Binary>(y: F, x: F, up: bool) -> F {
    let pi_cache = pi();
    let pi_bounds = &*pi_cache;
    let pi_up = pick(pi_bounds, up);
    let pi_dn = pick(pi_bounds, !up);
    let half_pi = pi_up / k::integer(2);
    let neg_half_pi = -(pi_dn / k::integer(2));

    if k::is_zero(y) {
        return if k::cmp(x, k::zero()).is_gt() {
            k::zero()
        } else {
            k::round(pi_up, up)
        };
    }

    let y_neg = k::negative(y);

    if k::is_zero(x) {
        return k::round(if y_neg { &neg_half_pi } else { &half_pi }, up);
    }

    if !k::is_finite(y) || !k::is_finite(x) {
        let val = match (!k::is_finite(y), !k::is_finite(x), y_neg, k::negative(x)) {
            (true, false, false, _) => half_pi,
            (true, false, true, _) => neg_half_pi,
            (false, true, _, false) => k::integer(0),
            (false, true, false, true) => pi_up.clone(),
            (false, true, true, true) => -pi_dn,
            (true, true, false, false) => pi_up / k::integer(4),
            (true, true, true, false) => -(pi_dn / k::integer(4)),
            (true, true, false, true) => pi_up * k::integer(3) / k::integer(4),
            (true, true, true, true) => -(pi_dn * k::integer(3) / k::integer(4)),
            (false, false, _, _) => unreachable!(),
        };

        return k::round(&val, up);
    }

    let ratio = k::rational(y) / k::rational(x);
    let a = atan_rat(&ratio);
    let a_dir = pick(&a, up);

    let val = if !k::negative(x) {
        a_dir.clone()
    } else if !y_neg {
        pi_up + a_dir
    } else {
        a_dir - pi_dn
    };

    k::round(&val, up)
}

pub(crate) fn atan2<F: k::Binary>(
    y_bounds: Option<(F, F)>,
    x_bounds: Option<(F, F)>,
) -> Option<(F, F)> {
    let (Some((y_lo, y_hi)), Some((x_lo, x_hi))) = (y_bounds, x_bounds) else {
        return None;
    };

    let zero = k::zero();

    if k::is_zero(y_lo) && k::is_zero(y_hi) && k::is_zero(x_lo) && k::is_zero(x_hi) {
        return None;
    }

    if k::cmp(x_lo, zero).is_gt() {
        let lo = atan2_point(
            y_lo,
            if k::cmp(y_lo, zero).is_lt() {
                x_lo
            } else {
                x_hi
            },
            false,
        );
        let hi = atan2_point(
            y_hi,
            if k::cmp(y_hi, zero).is_gt() {
                x_lo
            } else {
                x_hi
            },
            true,
        );

        return Some((lo, hi));
    }

    if k::cmp(y_lo, zero).is_gt() {
        let lo = atan2_point(
            if k::cmp(x_hi, zero).is_ge() {
                y_lo
            } else {
                y_hi
            },
            x_hi,
            false,
        );
        let hi = atan2_point(
            if k::cmp(x_lo, zero).is_ge() {
                y_hi
            } else {
                y_lo
            },
            x_lo,
            true,
        );

        return Some((lo, hi));
    }

    if k::cmp(y_hi, zero).is_lt() {
        let lo = atan2_point(
            if k::cmp(x_lo, zero).is_ge() {
                y_lo
            } else {
                y_hi
            },
            x_lo,
            false,
        );
        let hi = atan2_point(
            if k::cmp(x_hi, zero).is_ge() {
                y_hi
            } else {
                y_lo
            },
            x_hi,
            true,
        );

        return Some((lo, hi));
    }

    if k::cmp(x_hi, zero).is_lt() && k::cmp(y_lo, zero).is_ge() {
        let pi_cache = pi();
        let (_, pu) = &*pi_cache;
        let lo = atan2_point(y_hi, x_hi, false);
        let hi = if k::is_zero(y_lo) {
            k::round(pu, true)
        } else {
            atan2_point(y_lo, x_lo, true)
        };

        return Some((lo, hi));
    }

    // Box crosses the negative real branch cut or contains the origin.
    let pi_cache = pi();
    let (_, pu) = &*pi_cache;

    Some((k::round(&(-pu), false), k::round(pu, true)))
}

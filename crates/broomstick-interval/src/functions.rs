use std::sync::LazyLock;

use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_traits::{One, Signed, Zero};

use super::kernel as k;
use k::Rational;

fn atan_inv_int(q: u32, scale: &BigUint) -> (BigInt, BigInt) {
    let mut power = BigUint::from(q);
    let mut lower = BigInt::zero();
    let mut upper = BigInt::zero();

    for i in 0u32.. {
        let d = &power * BigUint::from(2 * i + 1);
        let term = scale / &d;
        let lo = BigInt::from(term.clone());
        let hi = &lo + if &term * &d == *scale { 0 } else { 1 };

        if term.is_zero() {
            if i % 2 == 0 {
                upper += 1;
            } else {
                lower -= 1;
            }

            break;
        }

        if i % 2 == 0 {
            lower += lo;
            upper += hi;
        } else {
            lower -= hi;
            upper -= lo;
        }

        power *= q * q;
    }

    (lower, upper)
}

// Machin's identity π = 16 atan(1/5) - 4 atan(1/239). Each term is
// enclosed by integer division on a 1216-bit fixed-point grid; the first
// omitted alternating term bounds the remaining tail. Width < 2^-1200.

/// Certified lower and upper rational limits on pi.
pub fn pi() -> &'static (Rational, Rational) {
    static PI: LazyLock<(Rational, Rational)> = LazyLock::new(|| {
        let scale = BigUint::one() << 1216usize;
        let (a, b) = atan_inv_int(5, &scale);
        let (c, d) = atan_inv_int(239, &scale);
        let denominator = BigInt::from(scale);

        (
            Rational::new(16 * a - 4 * d, denominator.clone()),
            Rational::new(16 * b - 4 * c, denominator),
        )
    });

    &PI
}

// Euler's identity atan(1/2) = atan(1/3) + atan(1/7). Width < 2^-240.
fn atan_half() -> &'static (Rational, Rational) {
    static ATAN_HALF: LazyLock<(Rational, Rational)> = LazyLock::new(|| {
        let scale = BigUint::one() << 256usize;
        let (a, b) = atan_inv_int(3, &scale);
        let (c, d) = atan_inv_int(7, &scale);
        let denominator = BigInt::from(scale);

        (
            Rational::new(a + c, denominator.clone()),
            Rational::new(b + d, denominator),
        )
    });

    &ATAN_HALF
}

// ln(2) = 2 * sum_{i >= 0} 1 / ((2i + 1) * 3^(2i + 1)).
// All terms are positive; once scale / d == 0, the geometric tail is
// < (9 / 8) / d < 2 / scale. Width < 2^-240.
fn ln2() -> &'static (Rational, Rational) {
    static LN2: LazyLock<(Rational, Rational)> = LazyLock::new(|| {
        let scale = BigUint::one() << 256usize;
        let mut power = BigUint::from(3u32);
        let mut lower = BigInt::zero();
        let mut upper = BigInt::zero();

        for i in 0u32.. {
            let d = &power * BigUint::from(2 * i + 1);
            let term = &scale / &d;
            let lo = BigInt::from(term.clone());
            let hi = &lo + if &term * &d == scale { 0 } else { 1 };

            if term.is_zero() {
                upper += 2;
                break;
            }

            lower += lo;
            upper += hi;
            power *= 9u32;
        }

        let denominator = BigInt::from(scale);

        (
            Rational::new(2 * lower, denominator.clone()),
            Rational::new(2 * upper, denominator),
        )
    });

    &LN2
}

type Fixed = (BigInt, BigInt);

fn fixed(value: &Rational, scale: &BigInt) -> Fixed {
    let n = value.numer() * scale;
    (n.div_floor(value.denom()), n.div_ceil(value.denom()))
}

fn mul(a: &Fixed, b: &Fixed, scale: &BigInt) -> Fixed {
    let products = [&a.0 * &b.0, &a.0 * &b.1, &a.1 * &b.0, &a.1 * &b.1];

    (
        products.iter().min().unwrap().div_floor(scale),
        products.iter().max().unwrap().div_ceil(scale),
    )
}

fn taylor(range: &(Rational, Rational), cosine: bool) -> (Rational, Rational) {
    let magnitude = range.0.abs().max(range.1.abs());

    if magnitude < Rational::new(BigInt::one(), BigInt::one() << 32usize) {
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

    let scale = BigInt::one() << 192usize;
    let x = (fixed(&range.0, &scale).0, fixed(&range.1, &scale).1);
    let x2 = mul(&x, &x, &scale);
    let mut term = if cosine {
        (scale.clone(), scale.clone())
    } else {
        x
    };

    let mut sum = term.clone();

    // For |x| <= 13, the Lagrange remainder after degree >= 254 is
    // <= 13^255/255! < 2^-192. Every polynomial operation is also enclosed.
    for j in 1..128i64 {
        let product = mul(&term, &x2, &scale);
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

    (
        Rational::new(sum.0 - 1, scale.clone()),
        Rational::new(sum.1 + 1, scale),
    )
}

pub(super) fn trig<F: k::Binary>(bounds: Option<(F, F)>, cosine: bool) -> Option<(F, F)> {
    bounds.map(|(a, b)| {
        let unit = k::round::<F>(&k::integer(1), false);
        let entire = || (k::negate(unit), unit);

        if !k::is_finite(a) || !k::is_finite(b) {
            return entire();
        }

        let (a, b) = (k::rational(a), k::rational(b));
        let (pl, pu) = pi();

        if &b - &a >= pl * k::integer(2) {
            return entire();
        }

        let pm = (pl + pu) / k::integer(2);

        // Center the reduced lower endpoint around zero. Moving a tiny
        // negative angle up to 2π would lose its relative precision in the
        // fixed-point Taylor series and bypass the small-angle bounds.
        let turns = (&a + &pm) / (pm * k::integer(2));
        let turns = turns.numer().div_floor(turns.denom());
        let multiplier = Rational::from_integer(turns * 2);
        let shifts = if multiplier.is_negative() {
            (&multiplier * pu, &multiplier * pl)
        } else {
            (&multiplier * pl, &multiplier * pu)
        };

        let ar = (&a - &shifts.1, &a - &shifts.0);
        let br = (&b - &shifts.1, &b - &shifts.0);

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
            let (cl, cu) = if index < 0 {
                (pu * &factor, pl * &factor)
            } else {
                (pl * &factor, pu * &factor)
            };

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

pub(super) fn tan<F: k::Binary>(
    bounds: Option<(F, F)>,
) -> Result<Option<(F, F)>, super::EnclosureError> {
    let Some((a, b)) = bounds else {
        return Ok(None);
    };

    if !k::is_finite(a) || !k::is_finite(b) {
        return Err(super::EnclosureError::OutsideDomain);
    }

    let (a, b) = (k::rational(a), k::rational(b));
    let (pl, pu) = pi();

    if &b - &a >= *pl {
        return Err(super::EnclosureError::OutsideDomain);
    }

    let pm = (pl + pu) / k::integer(2);
    let half = Rational::new(BigInt::one(), BigInt::from(2));
    let shifted = &a / &pm + &half;
    let branch = shifted.numer().div_floor(shifted.denom());

    let scale_pi = |factor: &Rational| -> (Rational, Rational) {
        if factor.is_negative() {
            (factor * pu, factor * pl)
        } else {
            (factor * pl, factor * pu)
        }
    };

    let left_pole = scale_pi(&(Rational::from_integer(branch.clone()) - &half));
    let right_pole = scale_pi(&(Rational::from_integer(branch.clone()) + &half));

    if a <= left_pole.1 || b >= right_pole.0 {
        return Err(super::EnclosureError::OutsideDomain);
    }

    let k_shift = scale_pi(&Rational::from_integer(branch));
    let ar = (&a - &k_shift.1, &a - &k_shift.0);
    let br = (&b - &k_shift.1, &b - &k_shift.0);

    let tan_at = |r: &(Rational, Rational), up: bool| -> Result<F, super::EnclosureError> {
        let (sl, su) = taylor(r, false);
        let (cl, cu) = taylor(r, true);

        if !cl.is_positive() {
            return Err(super::EnclosureError::OutsideDomain);
        }

        let val = if up {
            if su.is_negative() { su / cu } else { su / cl }
        } else if sl.is_negative() {
            sl / cl
        } else {
            sl / cu
        };

        Ok(k::round(&val, up))
    };

    Ok(Some((tan_at(&ar, false)?, tan_at(&br, true)?)))
}

fn exp_taylor(range: &(Rational, Rational)) -> (Rational, Rational) {
    let scale = BigInt::one() << 192usize;
    let r = (fixed(&range.0, &scale).0, fixed(&range.1, &scale).1);
    let mut term = (scale.clone(), scale.clone());
    let mut sum = term.clone();

    // For |r| <= 0.5, the tail after j = 56 is <= 2 * 0.5^57 / 57! < 2^-300 << 2^-192.
    for j in 1..=56i64 {
        let product = mul(&term, &r, &scale);
        let denom = BigInt::from(j);

        term = (product.0.div_floor(&denom), product.1.div_ceil(&denom));
        sum.0 += &term.0;
        sum.1 += &term.1;
    }

    (
        Rational::new(sum.0 - 1, scale.clone()),
        Rational::new(sum.1 + 1, scale),
    )
}

fn exp_point<F: k::Binary>(x: F, up: bool) -> F {
    if k::is_zero(x) {
        return k::one();
    }

    if !k::is_finite(x) {
        return if k::negative(x) {
            k::zero()
        } else {
            k::infinity(false)
        };
    }

    let (sig, pow) = k::decode(x);
    let e_log2 = pow + sig.ilog2() as i32;

    if e_log2 >= 10 {
        return if k::negative(x) {
            if up { F::from_bits(1) } else { k::zero() }
        } else if up {
            k::infinity(false)
        } else {
            F::from_bits(F::INFINITY_BITS - 1)
        };
    }

    let rx = k::rational(x);

    if e_log2 < -32 {
        let one = k::integer(1);
        let val = if up {
            if rx.is_negative() {
                &one + &rx + &rx * &rx / k::integer(2)
            } else {
                &one + &rx + &rx * &rx
            }
        } else {
            &one + &rx
        };

        return k::round(&val, up);
    }

    let (l2_lo, l2_hi) = ln2();
    let l2_mid = (l2_lo + l2_hi) / k::integer(2);
    let q = &rx / &l2_mid + Rational::new(BigInt::one(), BigInt::from(2));
    let k_int = q.numer().div_floor(q.denom());
    let k_rat = Rational::from_integer(k_int.clone());

    let r = if k_rat.is_negative() {
        (&rx - &k_rat * l2_lo, &rx - &k_rat * l2_hi)
    } else {
        (&rx - &k_rat * l2_hi, &rx - &k_rat * l2_lo)
    };

    let (lo, hi) = exp_taylor(&r);
    let k_i32 = k_int
        .to_string()
        .parse::<i32>()
        .expect("reduced exp exponent fits i32");

    let scale_pow2 = |v: Rational| -> Rational {
        if k_i32 >= 0 {
            v * Rational::from_integer(BigInt::one() << k_i32 as usize)
        } else {
            v / Rational::from_integer(BigInt::one() << (-k_i32) as usize)
        }
    };

    let val = scale_pow2(if up { hi } else { lo });

    k::round(&val, up)
}

pub(super) fn exp<F: k::Binary>(bounds: Option<(F, F)>) -> Option<(F, F)> {
    bounds.map(|(a, b)| (exp_point(a, false), exp_point(b, true)))
}

fn ln_point<F: k::Binary>(x: F, up: bool) -> F {
    if !k::is_finite(x) {
        return k::infinity(false);
    }

    if k::cmp(x, k::one()).is_eq() {
        return k::zero();
    }

    let (sig, pow) = k::decode(x);
    let top = sig.ilog2() as usize;
    let mut e = pow + top as i32;
    let mut m = Rational::new(BigInt::from(sig), BigInt::one() << top);

    if &m * &m > k::integer(2) {
        m /= k::integer(2);
        e += 1;
    }

    let one = k::integer(1);
    let t = (&m - &one) / (&m + &one);

    let (ln_m_lo, ln_m_hi) =
        if e == 0 && t.abs() < Rational::new(BigInt::one(), BigInt::one() << 32usize) {
            let two_t = &t * k::integer(2);
            let t3 = &t * &t * &t;

            if t.is_negative() {
                (&two_t + &t3, two_t)
            } else {
                (two_t.clone(), two_t + t3)
            }
        } else {
            let scale = BigInt::one() << 192usize;
            let tf = fixed(&t, &scale);
            let t2 = mul(&tf, &tf, &scale);
            let mut term = tf;
            let mut sum = term.clone();

            // |t| < 0.172, so tail after j = 40 is < 2^-210 << 2^-192.
            for j in 1..=40i64 {
                term = mul(&term, &t2, &scale);
                let denom = BigInt::from(2 * j + 1);

                sum.0 += term.0.div_floor(&denom);
                sum.1 += term.1.div_ceil(&denom);
            }

            (
                Rational::new(2 * (sum.0 - 1), scale.clone()),
                Rational::new(2 * (sum.1 + 1), scale),
            )
        };

    let (l2_lo, l2_hi) = ln2();
    let e_rat = k::integer(i64::from(e));
    let val = if up {
        ln_m_hi
            + if e >= 0 {
                &e_rat * l2_hi
            } else {
                &e_rat * l2_lo
            }
    } else {
        ln_m_lo
            + if e >= 0 {
                &e_rat * l2_lo
            } else {
                &e_rat * l2_hi
            }
    };

    k::round(&val, up)
}

pub(super) fn ln<F: k::Binary>(
    bounds: Option<(F, F)>,
) -> Result<Option<(F, F)>, super::EnclosureError> {
    let Some((a, b)) = bounds else {
        return Ok(None);
    };

    if k::cmp(a, k::zero()).is_le() {
        return Err(super::EnclosureError::OutsideDomain);
    }

    Ok(Some((ln_point(a, false), ln_point(b, true))))
}

fn atan_small(v: &Rational) -> (Rational, Rational) {
    if v.is_zero() {
        return (k::integer(0), k::integer(0));
    }

    if v.abs() < Rational::new(BigInt::one(), BigInt::one() << 32usize) {
        let v3 = v * v * v / k::integer(3);

        return if v.is_negative() {
            (v.clone(), v - v3)
        } else {
            (v - v3, v.clone())
        };
    }

    let scale = BigInt::one() << 192usize;
    let vf = fixed(v, &scale);
    let v2 = mul(&vf, &vf, &scale);
    let mut power = vf;
    let mut sum = power.clone();

    // For |v| <= 1/4, the alternating tail after j = 49 is <= (1/4)^101 / 101 < 2^-208 << 2^-192.
    for j in 1..=49i64 {
        power = mul(&power, &v2, &scale);
        let denom = BigInt::from(2 * j + 1);

        if j % 2 == 1 {
            sum.0 += (-&power.1).div_floor(&denom);
            sum.1 += (-&power.0).div_ceil(&denom);
        } else {
            sum.0 += power.0.div_floor(&denom);
            sum.1 += power.1.div_ceil(&denom);
        }
    }

    (
        Rational::new(sum.0 - 1, scale.clone()),
        Rational::new(sum.1 + 1, scale),
    )
}

fn atan_unit(u: &Rational) -> (Rational, Rational) {
    let quarter = Rational::new(BigInt::one(), BigInt::from(4));
    let half = Rational::new(BigInt::one(), BigInt::from(2));
    let three_quarters = Rational::new(BigInt::from(3), BigInt::from(4));

    if u <= &quarter {
        atan_small(u)
    } else if u <= &three_quarters {
        let v = (u - &half) / (k::integer(1) + u * &half);
        let (c_lo, c_hi) = atan_half();
        let (t_lo, t_hi) = atan_small(&v);

        (c_lo + t_lo, c_hi + t_hi)
    } else {
        let v = (u - k::integer(1)) / (k::integer(1) + u);
        let (pl, pu) = pi();
        let (t_lo, t_hi) = atan_small(&v);

        (pl / k::integer(4) + t_lo, pu / k::integer(4) + t_hi)
    }
}

fn atan_point<F: k::Binary>(x: F, up: bool) -> F {
    if k::is_zero(x) {
        return k::zero();
    }

    if k::negative(x) {
        return k::negate(atan_point(k::abs_bits(x), !up));
    }

    let (pl, pu) = pi();
    let half_pi_lo = pl / k::integer(2);
    let half_pi_hi = pu / k::integer(2);

    if !k::is_finite(x) {
        return k::round(if up { &half_pi_hi } else { &half_pi_lo }, up);
    }

    let (sig, pow) = k::decode(x);
    let e = pow + sig.ilog2() as i32;
    let rx = k::rational(x);

    if e >= 60 {
        let val = if up {
            half_pi_hi
        } else {
            half_pi_lo - rx.recip()
        };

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

    let (lo, hi) = if rx <= k::integer(1) {
        atan_unit(&rx)
    } else {
        let (u_lo, u_hi) = atan_unit(&rx.recip());
        (half_pi_lo - u_hi, half_pi_hi - u_lo)
    };

    k::round(if up { &hi } else { &lo }, up)
}

pub(super) fn atan<F: k::Binary>(bounds: Option<(F, F)>) -> Option<(F, F)> {
    bounds.map(|(a, b)| (atan_point(a, false), atan_point(b, true)))
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_traits::One;

    use super::*;

    #[test]
    fn pi_and_taylor_error_constants_have_independent_bounds() {
        let reference: Vec<_> = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/enclosure_pi_reference.txt"
        ))
        .lines()
        .filter(|s| !s.starts_with('#'))
        .map(|s| k::decimal(s).unwrap())
        .collect();

        let (pl, pu) = (
            std::f64::consts::PI,
            f64::from_bits(std::f64::consts::PI.to_bits() + 1),
        );

        assert!(k::rational(pl) <= reference[0] && k::rational(pu) >= reference[1]);

        let (lo, hi) = pi();

        assert!(lo <= &reference[0] && &reference[1] <= hi);
        assert!(hi - lo < Rational::new(BigInt::one(), BigInt::one() << 1200usize));

        let factorial = (1..=255).fold(BigInt::one(), |product, n| product * n);

        assert!(
            Rational::new(BigInt::from(13).pow(255), factorial)
                < Rational::new(BigInt::one(), BigInt::one() << 192usize)
        );

        let (l2_lo, l2_hi) = ln2();
        let ln2_f64 = std::f64::consts::LN_2;

        assert!(k::rational(f64::from_bits(ln2_f64.to_bits() - 1)) < *l2_lo);
        assert!(*l2_hi < k::rational(f64::from_bits(ln2_f64.to_bits() + 1)));
        assert!(l2_hi - l2_lo < Rational::new(BigInt::one(), BigInt::one() << 240usize));

        let (ah_lo, ah_hi) = atan_half();
        let ah_f64 = 0.5_f64.atan();

        assert!(k::rational(f64::from_bits(ah_f64.to_bits() - 1)) < *ah_lo);
        assert!(*ah_hi < k::rational(f64::from_bits(ah_f64.to_bits() + 1)));
        assert!(ah_hi - ah_lo < Rational::new(BigInt::one(), BigInt::one() << 240usize));
    }
}

use std::sync::LazyLock;

use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_traits::{One, Signed, Zero};

use super::kernel as k;
use k::Rational;

// Machin's identity π = 16 atan(1/5) - 4 atan(1/239). Each term is
// enclosed by integer division on a 1216-bit fixed-point grid; the first
// omitted alternating term bounds the remaining tail. Width < 2^-1200.

/// Certified lower and upper rational limits on pi.
pub fn pi() -> &'static (Rational, Rational) {
    static PI: LazyLock<(Rational, Rational)> = LazyLock::new(|| {
        let scale = BigUint::one() << 1216usize;
        let atan = |q: u32| {
            let mut power = BigUint::from(q);
            let mut lower = BigInt::zero();
            let mut upper = BigInt::zero();

            for i in 0u32.. {
                let d = &power * BigUint::from(2 * i + 1);
                let term = &scale / &d;
                let lo = BigInt::from(term.clone());
                let hi = &lo + if &term * &d == scale { 0 } else { 1 };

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
        };

        let (a, b) = atan(5);
        let (c, d) = atan(239);
        let denominator = BigInt::from(scale);

        (
            Rational::new(16 * a - 4 * d, denominator.clone()),
            Rational::new(16 * b - 4 * c, denominator),
        )
    });

    &PI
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

#[cfg(test)]
mod tests {
    use super::*;
    use num_bigint::BigInt;
    use num_traits::One;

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
    }
}

use broomstick_core::compensated::{two_prod, two_sum};
use broomstick_core::{Arithmetic, Elementary, Float, Magnitude, One, ProductBounds, Scaled, Zero};

use crate::{LengthMismatch, ProductAccumulator, ProductElement};

/// Extended-range Hermitian inner product represented by `mantissa * scale`.
///
/// The two components share one scale. A component smaller than the other
/// by more than the precision's full exponent range may round to zero.
/// Use [`crate::adaptive_dot`] for independent rounding of the final components.
#[derive(Clone, Copy, Debug)]
pub struct ScaledDot<T: Arithmetic> {
    /// Normalized component of the result, before applying the common scale.
    pub mantissa: T,
    /// Common multiplier, kept separate to avoid premature rounding.
    pub scale: Scaled<T::Real>,
}

impl<T: Arithmetic> ScaledDot<T> {
    /// Whether both the mantissa and its scale are finite.
    #[inline]
    pub fn is_finite(&self) -> bool {
        self.mantissa.is_finite() && self.scale.is_finite()
    }

    /// Whether this product represents zero.
    #[inline]
    pub fn is_zero(&self) -> bool {
        self.mantissa == T::ZERO || self.scale.is_zero()
    }

    /// Divide the real components, applying both scales before rounding.
    #[inline]
    pub fn div_real(self, other: Self) -> T::Real {
        let num = self.scale.product(Scaled::new(self.mantissa.real()));
        let den = other.scale.product(Scaled::new(other.mantissa.real()));

        num.ratio(den)
    }
}

impl<T: ProductElement> ScaledDot<T> {
    /// Multiply by a scalar while keeping the result in extended range.
    /// Use `a.times(x).ratio(b.times(y))` to evaluate `(a * x) / (b * y)`.
    pub fn times(self, factor: T) -> Self {
        let mut product = ProductAccumulator::new();
        product.add_product(self.mantissa, factor);

        let (mantissa, scale) = product.normalized();

        Self {
            mantissa,
            scale: self.scale.product(scale),
        }
    }

    /// Divide two scaled products and round the real and imaginary parts
    /// independently. Their magnitude need not fit in the backing float.
    pub fn ratio(self, other: Self) -> T {
        if other.mantissa.imag() == T::Real::ZERO {
            let divisor = other.scale.product(Scaled::new(other.mantissa.real()));
            let component = |x| self.scale.product(Scaled::new(x)).ratio(divisor);

            return T::from_parts(
                component(self.mantissa.real()),
                component(self.mantissa.imag()),
            );
        }

        // Form a * conj(b) and |b|² in extended range. Normalizing a
        // complex number by its rounded magnitude can turn both parts into
        // zeros even though the components themselves are representable.
        let mut numerator = T::State::default();
        T::add_product(&mut numerator, self.mantissa, other.mantissa.conj());

        let (re, im) = T::parts(numerator);
        let mut norm = crate::ScaledSum::new();

        for x in [other.mantissa.real(), other.mantissa.imag()] {
            let x = Scaled::new(x);
            norm.add_product(x, x);
        }

        let divisor = other.scale.product(norm.total());

        T::from_parts(
            re.product(self.scale).ratio(divisor),
            im.product(self.scale).ratio(divisor),
        )
    }
}

#[cold]
fn inf_norm<T: ProductElement>(values: &[T]) -> T::Real {
    let mut max = T::Real::ZERO;

    for &x in values {
        let m = x.abs();

        if m.is_nan() {
            return m;
        }

        max = max.max(m);
    }

    max
}

/// Return a direct dot when the products and sum fit, plus the two infinity
/// norms used by the Hermitian checks. Avoid dividing either vector by its
/// largest entry, which can erase a factor before it meets its counterpart.
#[inline]
fn direct_dot<T: ProductElement, const NORMS: bool>(
    a: &[T],
    b: &[T],
) -> (Option<T>, T::Real, T::Real) {
    // Reserve headroom for all n complex products (4 real products each) plus
    // squared-magnitude tracking without intermediate overflow or underflow.
    let bounds = ProductBounds::for_dot(T::Real::ONE, a.len());

    if bounds.lower() > bounds.upper() {
        let (sa, sb) = if NORMS {
            (inf_norm(a), inf_norm(b))
        } else {
            (T::Real::ZERO, T::Real::ZERO)
        };

        return (None, sa, sb);
    }

    let mut ca = T::Real::ZERO;
    let mut cb = T::Real::ZERO;
    let mut sq_a = T::Real::ZERO;
    let mut sq_b = T::Real::ZERO;
    let mut has_imag_a = false;
    let mut has_imag_b = false;
    let mut ok = true;
    let mut sum = T::ZERO;

    for (&x, &y) in a.iter().zip(b) {
        ok &= bounds.contains(x) & bounds.contains(y);

        if NORMS {
            let (aar, aai) = (x.real().abs(), x.imag().abs());
            let (bbr, bbi) = (y.real().abs(), y.imag().abs());

            ca = ca.max(aar).max(aai);
            cb = cb.max(bbr).max(bbi);

            if aai != T::Real::ZERO {
                has_imag_a = true;
                sq_a = sq_a.max(aar.mul_add(aar, aai * aai));
            } else if has_imag_a {
                sq_a = sq_a.max(aar * aar);
            }

            if bbi != T::Real::ZERO {
                has_imag_b = true;
                sq_b = sq_b.max(bbr.mul_add(bbr, bbi * bbi));
            } else if has_imag_b {
                sq_b = sq_b.max(bbr * bbr);
            }
        }

        sum = Arithmetic::mul_add(x.conj(), y, sum);
    }

    if !ok || !sum.is_finite() {
        let (sa, sb) = if NORMS {
            (inf_norm(a), inf_norm(b))
        } else {
            (T::Real::ZERO, T::Real::ZERO)
        };

        return (None, sa, sb);
    }

    let (sa, sb) = if NORMS {
        (
            if has_imag_a { sq_a.sqrt().max(ca) } else { ca },
            if has_imag_b { sq_b.sqrt().max(cb) } else { cb },
        )
    } else {
        (T::Real::ZERO, T::Real::ZERO)
    };

    (Some(sum), sa, sb)
}

fn extended_dot<T: ProductElement>(a: &[T], b: &[T]) -> ProductAccumulator<T> {
    let mut sum = ProductAccumulator::new();

    for (&x, &y) in a.iter().zip(b) {
        sum.add_product(x.conj(), y);
    }

    sum
}

/// Scaled Hermitian product followed by the left and right infinity norms.
pub type DotWithNorms<T> = (ScaledDot<T>, <T as Magnitude>::Real, <T as Magnitude>::Real);

/// Hermitian inner product and both infinity norms in a single scan on ordinary inputs.
///
/// # Errors
/// Returns [`LengthMismatch`] if the two slices differ in length.
#[inline]
pub fn scaled_dot_with_norms<T: ProductElement>(
    a: &[T],
    b: &[T],
) -> Result<DotWithNorms<T>, LengthMismatch> {
    LengthMismatch::check(a.len(), b.len())?;

    let (direct, sa, sb) = direct_dot::<T, true>(a, b);
    let (mantissa, scale) = match direct {
        Some(value) => (value, Scaled::new(T::Real::ONE)),
        None => extended_dot(a, b).normalized(),
    };

    Ok((ScaledDot { mantissa, scale }, sa, sb))
}

/// Round each component of a Hermitian product independently.
///
/// Uses fused multiply-add on ordinary inputs. Very small or large operands
/// and nonfinite partial sums trigger a second pass in extended range.
///
/// # Errors
/// Returns [`LengthMismatch`] if the two slices differ in length.
#[inline]
pub fn adaptive_dot<T: ProductElement>(a: &[T], b: &[T]) -> Result<T, LengthMismatch> {
    LengthMismatch::check(a.len(), b.len())?;

    Ok(direct_dot::<T, false>(a, b)
        .0
        .unwrap_or_else(|| extended_dot(a, b).rounded()))
}

#[inline]
fn dot2_scalar<F: Float>(a: &[F], b: &[F]) -> F {
    let mut iter = a.iter().zip(b);
    let Some((&x0, &y0)) = iter.next() else {
        return F::ZERO;
    };

    let (mut p, mut s) = two_prod(x0, y0);

    if !p.is_finite() {
        s = F::ZERO;
    }

    for (&x, &y) in iter {
        let (h, r) = two_prod(x, y);
        let (p_next, q) = two_sum(p, h);

        if p_next.is_finite() {
            s += q + r;
        } else {
            s = F::ZERO;
        }

        p = p_next;
    }

    if p.is_finite() { p + s } else { p }
}

/// Compensated real dot product using the Ogita–Rump–Oishi `Dot2` algorithm.
///
/// Applies error-free [`two_prod`] and [`two_sum`] transforms across 4-way
/// unrolled independent compensated accumulators with zero heap allocations,
/// achieving effectively double working precision (`~106` bits for `f64`,
/// `~48` bits for `f32`) and recovering full scalar accuracy on
/// ill-conditioned inner products up to condition numbers `κ ≈ 10^16` (in `f64`).
///
/// Operates within the backing float's finite exponent range; use
/// [`adaptive_dot`] or [`ScaledDot`] when individual products may overflow or
/// underflow.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `a` and `b` have different lengths.
pub fn dot2<F: Float>(a: &[F], b: &[F]) -> Result<F, LengthMismatch> {
    LengthMismatch::check(a.len(), b.len())?;

    if a.len() < 8 {
        return Ok(dot2_scalar(a, b));
    }

    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();

    let (mut p0, mut s0) = two_prod(a_chunks[0][0], b_chunks[0][0]);
    let (mut p1, mut s1) = two_prod(a_chunks[0][1], b_chunks[0][1]);
    let (mut p2, mut s2) = two_prod(a_chunks[0][2], b_chunks[0][2]);
    let (mut p3, mut s3) = two_prod(a_chunks[0][3], b_chunks[0][3]);

    for (ac, bc) in a_chunks[1..].iter().zip(&b_chunks[1..]) {
        let (h0, r0) = two_prod(ac[0], bc[0]);
        let (h1, r1) = two_prod(ac[1], bc[1]);
        let (h2, r2) = two_prod(ac[2], bc[2]);
        let (h3, r3) = two_prod(ac[3], bc[3]);

        let (np0, q0) = two_sum(p0, h0);
        let (np1, q1) = two_sum(p1, h1);
        let (np2, q2) = two_sum(p2, h2);
        let (np3, q3) = two_sum(p3, h3);

        p0 = np0;
        p1 = np1;
        p2 = np2;
        p3 = np3;

        s0 += q0 + r0;
        s1 += q1 + r1;
        s2 += q2 + r2;
        s3 += q3 + r3;
    }

    if !(p0.is_finite()
        && p1.is_finite()
        && p2.is_finite()
        && p3.is_finite()
        && s0.is_finite()
        && s1.is_finite()
        && s2.is_finite()
        && s3.is_finite())
    {
        return Ok(dot2_scalar(a, b));
    }

    let (p01, q01) = two_sum(p0, p1);
    let (p23, q23) = two_sum(p2, p3);
    let (mut p, q_all) = two_sum(p01, p23);
    let mut s = ((s0 + s1) + (s2 + s3)) + ((q01 + q23) + q_all);

    for (&x, &y) in a_rem.iter().zip(b_rem) {
        let (h, r) = two_prod(x, y);
        let (p_next, q) = two_sum(p, h);

        if p_next.is_finite() {
            s += q + r;
        } else {
            return Ok(dot2_scalar(a, b));
        }

        p = p_next;
    }

    if !p.is_finite() || !s.is_finite() {
        return Ok(dot2_scalar(a, b));
    }

    Ok(p + s)
}

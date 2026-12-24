use broomstick_core::{Arithmetic, Elementary, Float, Magnitude, One, Scaled, Zero};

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

fn tiny_component<R: Float>(v: R) -> bool {
    (v != R::ZERO) & (v.abs() < R::MIN_POSITIVE.sqrt())
}

/// Return a direct dot when the products and sum fit, plus the two infinity
/// norms used by the Hermitian checks. Avoid dividing either vector by its
/// largest entry, which can erase a factor before it meets its counterpart.
#[inline]
fn direct_dot<T: ProductElement>(a: &[T], b: &[T]) -> (Option<T>, T::Real, T::Real) {
    let mut sa = T::Real::ZERO;
    let mut sb = T::Real::ZERO;
    let mut tiny = false;
    let mut sum = T::ZERO;

    for (&x, &y) in a.iter().zip(b) {
        sa = sa.max(x.abs());
        sb = sb.max(y.abs());
        tiny |= tiny_component(x.real())
            | tiny_component(x.imag())
            | tiny_component(y.real())
            | tiny_component(y.imag());
        sum = Arithmetic::mul_add(x.conj(), y, sum);
    }

    if tiny || sa > T::Real::MAX.sqrt() || sb > T::Real::MAX.sqrt() {
        return (None, sa, sb);
    }

    // Retry an overflowing partial sum. Near-zero results are routine in
    // Arnoldi reorthogonalization, even for perfectly well-scaled data.
    (sum.abs().is_finite().then_some(sum), sa, sb)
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

    let (direct, sa, sb) = direct_dot(a, b);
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

    Ok(direct_dot(a, b)
        .0
        .unwrap_or_else(|| extended_dot(a, b).rounded()))
}

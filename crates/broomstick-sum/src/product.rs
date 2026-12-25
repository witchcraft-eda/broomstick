use broomstick_core::{Arithmetic, Float, Scaled};

use crate::ScaledSum;

/// How to expand products into independent extended-range component sums.
/// Implement this only for fields that support product accumulation.
pub trait ProductElement: Arithmetic {
    /// Zero-initialized component sums.
    type State: Default;

    /// Accumulate a single value.
    fn add_term(state: &mut Self::State, value: Self);

    /// Accumulate the individual real products in `a * b`.
    fn add_product(state: &mut Self::State, a: Self, b: Self);

    /// Accumulate the individual real products in `a * b * c`.
    fn add_triple(state: &mut Self::State, a: Self, b: Self, c: Self);

    /// Combine another accumulator state into `state`.
    fn merge(state: &mut Self::State, other: Self::State);

    /// Finish both components before rounding them.
    fn parts(state: Self::State) -> (Scaled<Self::Real>, Scaled<Self::Real>);

    /// Reconstruct the scalar from its rounded components.
    fn from_parts(real: Self::Real, imag: Self::Real) -> Self;

    /// Finish the magnitude in extended range.
    fn abs_total(state: Self::State) -> Scaled<Self::Real> {
        let (re, im) = Self::parts(state);
        re.hypot(im)
    }
}

impl<R: Float> ProductElement for R {
    type State = ScaledSum<R>;

    fn add_term(state: &mut Self::State, value: Self) {
        state.add(Scaled::new(value));
    }

    fn add_product(state: &mut Self::State, a: Self, b: Self) {
        state.add_product(Scaled::new(a), Scaled::new(b));
    }

    fn add_triple(state: &mut Self::State, a: Self, b: Self, c: Self) {
        state.add_chain(&[a, b, c]);
    }

    fn merge(state: &mut Self::State, other: Self::State) {
        state.merge(other);
    }

    fn parts(state: Self::State) -> (Scaled<R>, Scaled<R>) {
        (state.total(), Scaled::new(R::ZERO))
    }

    fn from_parts(real: Self, _: Self) -> Self {
        real
    }

    fn abs_total(state: Self::State) -> Scaled<R> {
        state.total().abs()
    }
}

/// Compensated sum of products with a separate exponent for each component.
#[derive(Debug)]
pub struct ProductAccumulator<T: ProductElement> {
    state: T::State,
}

impl<T: ProductElement> Default for ProductAccumulator<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: ProductElement> ProductAccumulator<T> {
    /// Start with an empty sum of zero.
    #[inline]
    pub fn new() -> Self {
        Self {
            state: T::State::default(),
        }
    }

    /// Add a real or complex term.
    #[inline]
    pub fn add_term(&mut self, value: T) {
        T::add_term(&mut self.state, value);
    }

    /// Subtract a real or complex term.
    #[inline]
    pub fn sub_term(&mut self, value: T) {
        self.add_term(-value);
    }

    /// Add `a * b` in extended range, including the rounding error of each real product.
    #[inline]
    pub fn add_product(&mut self, a: T, b: T) {
        T::add_product(&mut self.state, a, b);
    }

    /// Add `a * b * c` without rounding either intermediate product to the
    /// exponent range of the field. Complex products use separate real terms.
    #[inline]
    pub fn add_triple_product(&mut self, a: T, b: T, c: T) {
        T::add_triple(&mut self.state, a, b, c);
    }

    /// Subtract `a * b` in extended range, including the rounding error of each real product.
    #[inline]
    pub fn sub_product(&mut self, a: T, b: T) {
        self.add_product(-a, b);
    }

    /// Combine another product accumulator into this one without premature rounding.
    #[inline]
    pub fn merge(&mut self, other: Self) {
        T::merge(&mut self.state, other.state);
    }

    /// Return the magnitude of the accumulated value in extended range.
    #[inline]
    pub fn abs_total(self) -> Scaled<T::Real> {
        T::abs_total(self.state)
    }

    /// Return a coefficient and its positive, extended-range scale.
    ///
    /// For a finite nonzero total the largest component of the coefficient
    /// has magnitude one. A zero or non-finite total has unit scale. A much
    /// smaller complex component may underflow in this representation.
    /// Use [`Self::div_real`] to retain independent component exponents.
    pub fn normalized(self) -> (T, Scaled<T::Real>) {
        let (re, im) = T::parts(self.state);
        let scale = if im.abs_greater_than(re) {
            im.abs()
        } else {
            re.abs()
        };

        if scale.is_zero() || !re.is_finite() || !im.is_finite() {
            return (
                T::from_parts(re.rounded(), im.rounded()),
                Scaled::new(T::Real::from_f64(1.0)),
            );
        }

        (T::from_parts(re.ratio(scale), im.ratio(scale)), scale)
    }

    /// Divide each accumulated component by a real divisor before rounding
    /// the result to the range of the field.
    pub fn div_real(self, rhs: T::Real) -> T {
        let (re, im) = T::parts(self.state);
        let divisor = Scaled::new(rhs);

        T::from_parts(re.ratio(divisor), im.ratio(divisor))
    }

    /// Finish the reduction in the input precision.
    pub fn total(self) -> T {
        self.rounded()
    }

    /// Round each component of the result back to its original precision and range.
    #[inline]
    pub fn rounded(self) -> T {
        let (re, im) = T::parts(self.state);
        T::from_parts(re.rounded(), im.rounded())
    }
}

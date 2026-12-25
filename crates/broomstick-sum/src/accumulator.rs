use core::marker::PhantomData;

use super::{Accumulable, Neumaier, ProductAccumulable, SumAlgorithm};

/// Streaming typed accumulation, using [`Neumaier`] by default.
pub struct Accumulator<Q: Accumulable, A: SumAlgorithm = Neumaier> {
    state: Q::State<A>,
    marker: PhantomData<(Q, A)>,
}

impl<Q: Accumulable, A: SumAlgorithm> Clone for Accumulator<Q, A>
where
    Q::State<A>: Clone,
{
    fn clone(&self) -> Self {
        Self {
            state: self.state.clone(),
            marker: PhantomData,
        }
    }
}

impl<Q: Accumulable, A: SumAlgorithm> Copy for Accumulator<Q, A> where Q::State<A>: Copy {}

impl<Q: Accumulable, A: SumAlgorithm> core::fmt::Debug for Accumulator<Q, A>
where
    Q::State<A>: core::fmt::Debug,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Accumulator")
            .field("state", &self.state)
            .finish()
    }
}

impl<Q: Accumulable> Accumulator<Q> {
    /// Start a Neumaier sum. The first call to [`Self::add`] can determine the type.
    ///
    /// # Examples
    ///
    /// ```
    #[cfg_attr(any(doc, doctest), doc = "use broomstick_sum::Accumulator;")]
    #[cfg_attr(not(any(doc, doctest)), doc = "use broomstick::sum::Accumulator;")]
    ///
    /// let mut total = Accumulator::new();
    /// total.add(2.0_f64);
    /// total.add(3.0);
    /// assert_eq!(total.total(), 5.0);
    /// ```
    pub fn new() -> Self {
        Self::default()
    }

    /// Select a summation policy explicitly, for example
    /// `Accumulator::with_algorithm(WideNeumaier)` for a wider sum of `f32` values.
    /// The algorithm type determines the policy. Its value is discarded.
    pub fn with_algorithm<A: SumAlgorithm>(_: A) -> Accumulator<Q, A> {
        Accumulator::default()
    }
}

impl<Q: Accumulable, A: SumAlgorithm> Accumulator<Q, A> {
    /// Append a value.
    pub fn add(&mut self, value: Q) {
        self.add_ref(&value);
    }

    /// Append a borrowed value.
    pub fn add_ref(&mut self, value: &Q) {
        value.accumulate::<A>(&mut self.state);
    }

    /// Combine another accumulator into this one without premature rounding.
    ///
    /// Preserves running compensations so parallel reductions can combine
    /// thread-local accumulators before rounding to the final total.
    pub fn merge(&mut self, other: Self) {
        Q::merge::<A>(&mut self.state, other.state);
    }

    /// Finish the reduction, rounding once per component.
    pub fn total(self) -> Q::Total {
        Q::finish::<A>(self.state)
    }
}

impl<Q: ProductAccumulable, A: SumAlgorithm> Accumulator<Q, A> {
    /// Add `a * b` and its FMA rounding residual(s). Use [`crate::ProductAccumulator`]
    /// if intermediate products can overflow or underflow.
    #[inline]
    pub fn add_product(&mut self, a: Q, b: Q) {
        Q::accumulate_product::<A>(&mut self.state, a, b);
    }
}

impl<Q: Accumulable, A: SumAlgorithm> Default for Accumulator<Q, A> {
    fn default() -> Self {
        Self {
            state: Q::start::<A>(),
            marker: PhantomData,
        }
    }
}

impl<Q: Accumulable, A: SumAlgorithm> Extend<Q> for Accumulator<Q, A> {
    fn extend<T: IntoIterator<Item = Q>>(&mut self, iter: T) {
        for value in iter {
            self.add(value);
        }
    }
}

impl<Q: Accumulable, A: SumAlgorithm> FromIterator<Q> for Accumulator<Q, A> {
    fn from_iter<T: IntoIterator<Item = Q>>(iter: T) -> Self {
        let mut accumulator = Self::default();
        accumulator.extend(iter);
        accumulator
    }
}

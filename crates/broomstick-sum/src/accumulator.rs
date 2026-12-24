use std::marker::PhantomData;

use super::{Accumulable, Neumaier, SumAlgorithm};

/// Streaming typed accumulation, using [`Neumaier`] by default.
pub struct Accumulator<Q: Accumulable, A: SumAlgorithm = Neumaier> {
    state: Q::State<A>,
    marker: PhantomData<(Q, A)>,
}

impl<Q: Accumulable, A: SumAlgorithm> std::fmt::Debug for Accumulator<Q, A>
where
    Q::State<A>: std::fmt::Debug,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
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

    /// Finish the reduction, rounding once per component.
    pub fn total(self) -> Q::Total {
        Q::finish::<A>(self.state)
    }
}

impl Accumulator<f64> {
    /// Add a product and its FMA residual in f64. Use [`crate::ProductAccumulator`]
    /// if intermediate products can overflow or underflow.
    pub fn add_product(&mut self, a: f64, b: f64) {
        let product = a * b;
        self.add(product);

        if product.is_finite() {
            self.add(a.mul_add(b, -product));
        }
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

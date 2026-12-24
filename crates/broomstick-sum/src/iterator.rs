use crate::{Accumulable, Accumulator, SumAlgorithm};

/// Iterator reductions with an explicit summation policy.
pub trait SumExt: Iterator {
    /// Reduce in traversal order with a separate state per component.
    fn sum_with<A: SumAlgorithm>(self) -> <Self::Item as Accumulable>::Total
    where
        Self: Sized,
        Self::Item: Accumulable,
    {
        let mut sum = Accumulator::<Self::Item, A>::default();

        for value in self {
            sum.add(value);
        }

        sum.total()
    }
}

impl<I: Iterator> SumExt for I {}

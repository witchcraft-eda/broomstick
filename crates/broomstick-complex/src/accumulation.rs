//! Keep independent working state for the real and imaginary parts.

use broomstick_core::{Float, Scaled};
use broomstick_sum::{Accumulable, ProductAccumulable, ProductElement, ScaledSum, SumAlgorithm};

use crate::Complex;

impl<Q: Accumulable<Total = Q>> Accumulable for Complex<Q> {
    type Total = Self;
    type State<A: SumAlgorithm> = (Q::State<A>, Q::State<A>);

    fn start<A: SumAlgorithm>() -> Self::State<A> {
        (Q::start::<A>(), Q::start::<A>())
    }

    fn accumulate<A: SumAlgorithm>(&self, state: &mut Self::State<A>) {
        self.re.accumulate::<A>(&mut state.0);
        self.im.accumulate::<A>(&mut state.1);
    }

    fn merge<A: SumAlgorithm>(state: &mut Self::State<A>, other: Self::State<A>) {
        Q::merge::<A>(&mut state.0, other.0);
        Q::merge::<A>(&mut state.1, other.1);
    }

    fn finish<A: SumAlgorithm>(state: Self::State<A>) -> Self {
        let re = Q::finish::<A>(state.0);
        let im = Q::finish::<A>(state.1);

        Self::from_cartesian(re, im)
    }
}

impl<T: Float + ProductAccumulable<Total = T>> ProductAccumulable for Complex<T> {
    #[inline]
    fn accumulate_product<A: SumAlgorithm>(state: &mut Self::State<A>, a: Self, b: Self) {
        if a.re.is_finite() && a.im.is_finite() && b.re.is_finite() && b.im.is_finite() {
            T::accumulate_product::<A>(&mut state.0, a.re, b.re);

            if a.im != T::ZERO || b.im != T::ZERO {
                T::accumulate_product::<A>(&mut state.0, -a.im, b.im);
                T::accumulate_product::<A>(&mut state.1, a.re, b.im);
                T::accumulate_product::<A>(&mut state.1, a.im, b.re);
            }
        } else {
            let product = a * b;
            product.accumulate::<A>(state);
        }
    }
}

impl<T: Float> ProductElement for Complex<T> {
    type State = (ScaledSum<T>, ScaledSum<T>);

    #[inline]
    fn add_term(state: &mut Self::State, value: Self) {
        state.0.add(Scaled::new(value.re));
        state.1.add(Scaled::new(value.im));
    }

    #[inline]
    fn add_product(state: &mut Self::State, a: Self, b: Self) {
        let ar = Scaled::new(a.re);
        let ai = Scaled::new(a.im);
        let br = Scaled::new(b.re);
        let bi = Scaled::new(b.im);

        state.0.add_product(ar, br);
        state.0.add_product(ai.negative(), bi);

        state.1.add_product(ar, bi);
        state.1.add_product(ai, br);
    }

    #[inline]
    fn add_triple(state: &mut Self::State, a: Self, b: Self, c: Self) {
        let (re, im) = state;

        re.add_chain(&[a.re, b.re, c.re]);
        re.add_chain(&[-a.im, b.im, c.re]);
        re.add_chain(&[-a.re, b.im, c.im]);
        re.add_chain(&[-a.im, b.re, c.im]);

        im.add_chain(&[a.re, b.re, c.im]);
        im.add_chain(&[-a.im, b.im, c.im]);
        im.add_chain(&[a.re, b.im, c.re]);
        im.add_chain(&[a.im, b.re, c.re]);
    }

    #[inline]
    fn merge(state: &mut Self::State, other: Self::State) {
        state.0.merge(other.0);
        state.1.merge(other.1);
    }

    #[inline]
    fn parts(state: Self::State) -> (Scaled<T>, Scaled<T>) {
        (state.0.total(), state.1.total())
    }

    #[inline]
    fn from_parts(real: T, imag: T) -> Self {
        Complex::from_cartesian(real, imag)
    }
}

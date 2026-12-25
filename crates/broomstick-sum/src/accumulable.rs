use super::SumAlgorithm;

/// An additive value with a streaming state for each summation algorithm.
/// Implement this for custom linear values to participate in typed reductions.
/// Composite values retain a state for every component until `finish`.
pub trait Accumulable {
    /// The owned result, including when the input is a reference.
    type Total;

    /// The per-component working storage for this algorithm.
    type State<A: SumAlgorithm>;

    /// Create an empty reduction.
    fn start<A: SumAlgorithm>() -> Self::State<A>;

    /// Append one input, retaining any correction in the state.
    fn accumulate<A: SumAlgorithm>(&self, state: &mut Self::State<A>);

    /// Combine another reduction state into `state`.
    fn merge<A: SumAlgorithm>(state: &mut Self::State<A>, other: Self::State<A>);

    /// Combine the components and round to the result type.
    fn finish<A: SumAlgorithm>(state: Self::State<A>) -> Self::Total;
}

/// An [`Accumulable`] type whose pairwise products can be accumulated together
/// with their FMA rounding residuals in any [`SumAlgorithm`].
pub trait ProductAccumulable: Accumulable {
    /// Accumulate `a * b` and its rounding residual(s) into `state`.
    fn accumulate_product<A: SumAlgorithm>(state: &mut Self::State<A>, a: Self, b: Self);
}

impl<Q: Accumulable> Accumulable for &Q {
    type Total = Q::Total;

    type State<A: SumAlgorithm> = Q::State<A>;

    fn start<A: SumAlgorithm>() -> Self::State<A> {
        Q::start::<A>()
    }

    fn accumulate<A: SumAlgorithm>(&self, state: &mut Self::State<A>) {
        Q::accumulate::<A>(self, state);
    }

    fn merge<A: SumAlgorithm>(state: &mut Self::State<A>, other: Self::State<A>) {
        Q::merge::<A>(state, other);
    }

    fn finish<A: SumAlgorithm>(state: Self::State<A>) -> Self::Total {
        Q::finish::<A>(state)
    }
}

impl<Q: Accumulable, const N: usize> Accumulable for [Q; N] {
    type Total = [Q::Total; N];

    type State<A: SumAlgorithm> = [Q::State<A>; N];

    fn start<A: SumAlgorithm>() -> Self::State<A> {
        core::array::from_fn(|_| Q::start::<A>())
    }

    fn accumulate<A: SumAlgorithm>(&self, state: &mut Self::State<A>) {
        for (value, lane) in self.iter().zip(state) {
            value.accumulate::<A>(lane);
        }
    }

    fn merge<A: SumAlgorithm>(state: &mut Self::State<A>, other: Self::State<A>) {
        for (dst, src) in state.iter_mut().zip(other) {
            Q::merge::<A>(dst, src);
        }
    }

    fn finish<A: SumAlgorithm>(state: Self::State<A>) -> Self::Total {
        state.map(Q::finish::<A>)
    }
}

macro_rules! real_accumulation {
    ($ty:ty) => {
        impl Accumulable for $ty {
            type Total = Self;
            type State<A: SumAlgorithm> = A::State<Self>;

            fn start<A: SumAlgorithm>() -> Self::State<A> {
                A::start::<Self>()
            }

            fn accumulate<A: SumAlgorithm>(&self, state: &mut Self::State<A>) {
                A::add::<Self>(state, *self);
            }

            fn merge<A: SumAlgorithm>(state: &mut Self::State<A>, other: Self::State<A>) {
                A::merge::<Self>(state, other);
            }

            fn finish<A: SumAlgorithm>(state: Self::State<A>) -> Self {
                A::total::<Self>(state)
            }
        }

        impl ProductAccumulable for $ty {
            #[inline]
            fn accumulate_product<A: SumAlgorithm>(
                state: &mut Self::State<A>,
                a: Self,
                b: Self,
            ) {
                let product = a * b;
                A::add::<Self>(state, product);

                if product.is_finite() && product != 0.0 {
                    A::add::<Self>(
                        state,
                        broomstick_core::Arithmetic::mul_add(a, b, -product),
                    );
                }
            }
        }
    };
}

real_accumulation!(f32);
real_accumulation!(f64);

// Preserve the existing integer component sums for vectors and matrices.
macro_rules! integer_accumulation {
    ($($ty:ty),*) => {
        $(
            impl Accumulable for $ty {
                type Total = Self;

                type State<A: SumAlgorithm> = Self;

                fn start<A: SumAlgorithm>() -> Self {
                    0
                }

                fn accumulate<A: SumAlgorithm>(&self, state: &mut Self) {
                    *state += *self;
                }

                fn merge<A: SumAlgorithm>(state: &mut Self, other: Self) {
                    *state += other;
                }

                fn finish<A: SumAlgorithm>(state: Self) -> Self {
                    state
                }
            }
        )*
    };
}

integer_accumulation!(
    u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize
);

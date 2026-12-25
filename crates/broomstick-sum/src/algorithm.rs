//! Scalar summation policies for streaming reductions.

use broomstick_core::compensated::fast_sum_error;
use broomstick_core::{DoubleDouble, Float, Zero};

/// A scalar summation policy shared by typed streaming and iterator reductions.
/// Each component uses its own state in traversal order.
pub trait SumAlgorithm {
    /// Sum an iterator in traversal order using this policy.
    ///
    /// # Examples
    ///
    /// ```
    #[cfg_attr(
        any(doc, doctest),
        doc = "use broomstick_sum::{Neumaier, SumAlgorithm};"
    )]
    #[cfg_attr(
        not(any(doc, doctest)),
        doc = "use broomstick::sum::{Neumaier, SumAlgorithm};"
    )]
    /// assert_eq!(Neumaier::sum([1e16_f64, 1.0, -1e16]), 1.0);
    /// ```
    fn sum<S: Float>(values: impl IntoIterator<Item = S>) -> S {
        let mut state = Self::start::<S>();

        for value in values {
            Self::add(&mut state, value);
        }

        Self::total(state)
    }

    /// Working storage for one scalar lane.
    type State<S: Float>;

    /// Create the state for an empty reduction.
    fn start<S: Float>() -> Self::State<S>;

    /// Add a coordinate in the input precision.
    fn add<S: Float>(state: &mut Self::State<S>, value: S);

    /// Combine another accumulator state into `state` without premature rounding.
    fn merge<S: Float>(state: &mut Self::State<S>, other: Self::State<S>);

    /// Round the result to the input precision.
    fn total<S: Float>(state: Self::State<S>) -> S;
}

/// Neumaier compensation in the input's scalar precision.
///
/// Compensation improves many sums but does not guarantee correct rounding or
/// order independence. The initial value is positive zero. Non-finite running
/// sums follow ordinary float addition. The running sum, correction, and final
/// combination are all limited by the scalar's finite range. The recurrence
/// assumes gradual underflow and floating-point operations without reassociation.
#[derive(Clone, Copy, Debug)]
pub struct Neumaier;

impl SumAlgorithm for Neumaier {
    type State<S: Float> = Compensated<S>;

    fn start<S: Float>() -> Self::State<S> {
        Compensated::new()
    }

    fn add<S: Float>(state: &mut Self::State<S>, value: S) {
        state.add(value);
    }

    fn merge<S: Float>(state: &mut Self::State<S>, other: Self::State<S>) {
        state.merge(other);
    }

    fn total<S: Float>(state: Self::State<S>) -> S {
        state.total()
    }
}

/// Left-to-right ordinary addition starting with positive zero.
#[derive(Clone, Copy, Debug)]
pub struct Naive;

impl SumAlgorithm for Naive {
    type State<S: Float> = S;

    fn start<S: Float>() -> S {
        S::zero()
    }

    fn add<S: Float>(state: &mut S, value: S) {
        *state += value;
    }

    fn merge<S: Float>(state: &mut S, other: S) {
        *state += other;
    }

    fn total<S: Float>(state: S) -> S {
        state
    }
}

/// Kahan compensation in the input's scalar precision.
/// It can miss cancellations recovered by [`Neumaier`] and has the same range
/// and floating-point assumptions.
#[derive(Clone, Copy, Debug)]
pub struct Kahan;

impl SumAlgorithm for Kahan {
    type State<S: Float> = Compensated<S>;

    fn start<S: Float>() -> Self::State<S> {
        Compensated::new()
    }

    fn add<S: Float>(state: &mut Self::State<S>, value: S) {
        if !state.sum.is_finite() || !value.is_finite() {
            state.sum += value;
            state.correction = S::zero();
            return;
        }

        let adjusted = value - state.correction;
        let next = state.sum + adjusted;

        state.correction = if next.is_finite() {
            (next - state.sum) - adjusted
        } else {
            S::zero()
        };

        state.sum = next;
    }

    fn merge<S: Float>(state: &mut Self::State<S>, other: Self::State<S>) {
        if !state.sum.is_finite() || !other.sum.is_finite() {
            state.sum += other.sum;
            state.correction = S::zero();
            return;
        }

        let next = state.sum + other.sum;

        if !next.is_finite() {
            state.sum = next;
            state.correction = S::zero();
            return;
        }

        let err = if state.sum.abs() >= other.sum.abs() {
            fast_sum_error(state.sum, other.sum, next)
        } else {
            fast_sum_error(other.sum, state.sum, next)
        };
        let residual = (err - state.correction) - other.correction;

        state.sum = next;
        state.correction = S::zero();

        if residual != S::zero() {
            Self::add(state, residual);
        }
    }

    fn total<S: Float>(state: Self::State<S>) -> S {
        state.sum
    }
}

/// Neumaier compensation with f64 working precision, rounded once on output.
/// f32 inputs widen exactly before addition. The result retains the original
/// f32 type, so the final conversion can still overflow or discard low bits.
#[derive(Clone, Copy, Debug)]
pub struct WideNeumaier;

impl SumAlgorithm for WideNeumaier {
    type State<S: Float> = Compensated<f64>;

    fn start<S: Float>() -> Self::State<S> {
        Compensated::new()
    }

    fn add<S: Float>(state: &mut Self::State<S>, value: S) {
        state.add(value.to_f64());
    }

    fn merge<S: Float>(state: &mut Self::State<S>, other: Self::State<S>) {
        state.merge(other);
    }

    fn total<S: Float>(state: Self::State<S>) -> S {
        S::from_f64(state.total())
    }
}

/// Double-double (`~106`-bit) compensated summation policy.
///
/// Accumulates terms in [`DoubleDouble`] working precision using accurate
/// two-word error-free transformations and rounds once back to the input
/// precision on output. Recovers full `f64` accuracy on ill-conditioned sums
/// with condition numbers up to `κ ≈ 10^16` without heap allocation.
#[derive(Clone, Copy, Debug)]
pub struct ExactSum;

impl SumAlgorithm for ExactSum {
    type State<S: Float> = DoubleDouble;

    fn start<S: Float>() -> Self::State<S> {
        DoubleDouble::ZERO
    }

    fn add<S: Float>(state: &mut Self::State<S>, value: S) {
        let v = value.to_f64();

        if !state.rounded().is_finite() || !v.is_finite() {
            *state = DoubleDouble::from(state.rounded() + v);
            return;
        }

        *state += DoubleDouble::from(v);
    }

    fn merge<S: Float>(state: &mut Self::State<S>, other: Self::State<S>) {
        if !state.rounded().is_finite() || !other.rounded().is_finite() {
            *state = DoubleDouble::from(state.rounded() + other.rounded());
            return;
        }

        *state += other;
    }

    fn total<S: Float>(state: Self::State<S>) -> S {
        S::from_f64(state.rounded())
    }
}

/// Four-lane blocked Neumaier compensation in the input's scalar precision.
///
/// Distributes terms round-robin across four independent lanes and merges
/// the sums and corrections using Neumaier compensation. The different order
/// can change the result. If the merge alone overflows, it is retried using
/// an extended exponent.
#[derive(Clone, Copy, Debug)]
pub struct BlockedNeumaier;

impl SumAlgorithm for BlockedNeumaier {
    type State<S: Float> = BlockedCompensated<S>;

    fn start<S: Float>() -> Self::State<S> {
        BlockedCompensated::new()
    }

    fn add<S: Float>(state: &mut Self::State<S>, value: S) {
        state.add(value);
    }

    fn merge<S: Float>(state: &mut Self::State<S>, other: Self::State<S>) {
        state.merge(other);
    }

    fn total<S: Float>(state: Self::State<S>) -> S {
        state.total()
    }
}

#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct BlockedCompensated<S> {
    sums: [S; 4],
    corrections: [S; 4],
    lane: usize,
}

impl<S: Float> Default for BlockedCompensated<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: Float> BlockedCompensated<S> {
    pub fn new() -> Self {
        Self {
            sums: [S::zero(); 4],
            corrections: [S::zero(); 4],
            lane: 0,
        }
    }

    #[inline]
    pub fn from_lanes(sums: [S; 4], corrections: [S; 4]) -> Self {
        Self {
            sums,
            corrections,
            lane: 0,
        }
    }

    /// Accumulate four values in lane order, starting at the current lane.
    #[inline]
    pub fn add_block(&mut self, mut values: [S; 4]) {
        values.rotate_right(self.lane);

        for (i, value) in values.into_iter().enumerate() {
            neumaier_add(&mut self.sums[i], &mut self.corrections[i], value);
        }
    }

    /// Add the next value and advance to the following lane.
    #[inline]
    pub fn add(&mut self, value: S) {
        let lane = self.lane;
        neumaier_add(&mut self.sums[lane], &mut self.corrections[lane], value);
        self.lane = (lane + 1) & 3;
    }

    /// Combine another four-lane state into this one without premature rounding.
    pub fn merge(&mut self, other: Self) {
        for i in 0..4 {
            if !self.sums[i].is_finite() || !other.sums[i].is_finite() {
                self.sums[i] += other.sums[i];
                self.corrections[i] = S::zero();
            } else {
                neumaier_add(&mut self.sums[i], &mut self.corrections[i], other.sums[i]);

                if other.corrections[i] != S::zero() {
                    neumaier_add(
                        &mut self.sums[i],
                        &mut self.corrections[i],
                        other.corrections[i],
                    );
                }
            }
        }

        self.lane = (self.lane + other.lane) & 3;
    }

    pub fn total(self) -> S {
        // If any lane overflowed or saw NaN/Inf, fold running sums left-to-right
        // with ordinary float addition so non-finite semantics match `Neumaier`.
        if self.sums.iter().any(|s| !s.is_finite()) {
            return ((self.sums[0] + self.sums[1]) + self.sums[2]) + self.sums[3];
        }

        let mut merged = Compensated::new();

        for s in self.sums {
            merged.add(s);
        }

        for c in self.corrections {
            merged.add(c);
        }

        let total = merged.total();

        if total.is_finite() || self.corrections.iter().any(|c| !c.is_finite()) {
            return total;
        }

        // All 4 lane sums and corrections are finite, yet intermediate lane merging
        // overflowed (for example `[1e308, 1e308, -1e308, -1e308]`). Fold in extended
        // binary-exponent space on the stack and round once back to `S`.
        let mut scaled = crate::scaled::ScaledSum::<S>::new();

        for s in self.sums {
            scaled.add(broomstick_core::Scaled::new(s));
        }

        for c in self.corrections {
            scaled.add(broomstick_core::Scaled::new(c));
        }

        scaled.total().ratio(broomstick_core::Scaled::new(S::one()))
    }
}

#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct Compensated<S> {
    sum: S,
    correction: S,
}

impl<S: Float> Compensated<S> {
    fn new() -> Self {
        Self {
            sum: S::zero(),
            correction: S::zero(),
        }
    }

    fn add(&mut self, value: S) {
        neumaier_add(&mut self.sum, &mut self.correction, value);
    }

    fn merge(&mut self, other: Self) {
        if !self.sum.is_finite() || !other.sum.is_finite() {
            self.sum += other.sum;
            self.correction = S::zero();
            return;
        }

        self.add(other.sum);

        if other.correction != S::zero() {
            self.add(other.correction);
        }
    }

    fn total(self) -> S {
        self.sum + self.correction
    }
}

#[inline]
fn neumaier_add<S: Float>(sum: &mut S, correction: &mut S, value: S) {
    // Keep the running sum independent of the comparison for the correction.
    let next = *sum + value;

    if next.is_finite() {
        *correction += if sum.abs() >= value.abs() {
            fast_sum_error(*sum, value, next)
        } else {
            fast_sum_error(value, *sum, next)
        };
    } else {
        *correction = S::zero();
    }

    *sum = next;
}

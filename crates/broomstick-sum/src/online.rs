//! Mergeable online mean, variance, standard deviation, covariance, and correlation.
//!
//! Uses double-double significands with a separate `i32` binary exponent
//! internally so that both large constant offsets (e.g. `1e9 + [1.0, 2.0, 3.0]`)
//! and extreme scales (e.g. `1e200 * [1.0, 2.0, 3.0]`) remain accurate without
//! cancellation or spurious overflow, and parallel merges match single-pass
//! Welford/Chan/Pébay updates.

use core::ops::{Add, Div, Mul, Neg, Sub};

use broomstick_core::compensated::DoubleDouble;
use broomstick_core::scaled::{decompose, scale_pow2};
use broomstick_core::{Float, Zero};

/// Extended-range double-double scalar: normalized `DoubleDouble` mantissa in
/// `[1, 2)` paired with a saturating `i32` binary exponent.
#[derive(Clone, Copy, Debug)]
struct WideFloat {
    mant: DoubleDouble,
    exp: i32,
}

impl WideFloat {
    const ZERO: Self = Self {
        mant: DoubleDouble::ZERO,
        exp: 0,
    };

    #[inline]
    fn is_zero(self) -> bool {
        self.mant.is_zero()
    }

    #[inline]
    fn is_finite(self) -> bool {
        self.mant.rounded().is_finite()
    }

    #[inline]
    fn normalize(mant: DoubleDouble, exp: i32) -> Self {
        let hi = mant.rounded();

        if !hi.is_finite() {
            return Self {
                mant: DoubleDouble::from(hi),
                exp: 0,
            };
        }

        if hi == 0.0 {
            let lo = mant.lo();

            if lo == 0.0 {
                return Self::ZERO;
            }

            let (m, shift) = decompose(lo);

            return Self {
                mant: DoubleDouble::from(m),
                exp: exp.saturating_add(shift),
            };
        }

        let (_, shift) = decompose(hi);

        Self {
            mant: mant.shifted(-shift),
            exp: exp.saturating_add(shift),
        }
    }

    #[inline]
    fn from_f64(x: f64) -> Self {
        if !x.is_finite() {
            return Self {
                mant: DoubleDouble::from(x),
                exp: 0,
            };
        }

        if x == 0.0 {
            return Self::ZERO;
        }

        let (m, exp) = decompose(x);

        Self {
            mant: DoubleDouble::from(m),
            exp,
        }
    }

    #[inline]
    fn from_u64(n: u64) -> Self {
        if n == 0 {
            return Self::ZERO;
        }

        // Split into 32-bit halves so all 64 bits are represented exactly in DoubleDouble.
        let hi = ((n >> 32) as f64) * 4_294_967_296.0;
        let lo = (n & 0xffff_ffff) as f64;

        Self::normalize(DoubleDouble::from(hi) + DoubleDouble::from(lo), 0)
    }

    #[inline]
    fn sqrt(self) -> Self {
        if !self.is_finite() || self.mant < DoubleDouble::ZERO {
            return Self {
                mant: DoubleDouble::from(broomstick_core::Elementary::sqrt(self.mant.rounded())),
                exp: 0,
            };
        }

        if self.is_zero() {
            return Self::ZERO;
        }

        let (mant, exp) = if self.exp & 1 == 0 {
            (self.mant, self.exp)
        } else {
            (self.mant.shifted(1), self.exp.saturating_sub(1))
        };

        Self::normalize(mant.sqrt(), exp >> 1)
    }

    #[inline]
    fn to_float<F: Float>(self) -> F {
        if !self.is_finite() || self.is_zero() {
            return F::from_f64(self.mant.rounded());
        }

        F::from_f64(scale_pow2(self.mant.rounded(), self.exp))
    }
}

impl Neg for WideFloat {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self {
            mant: -self.mant,
            exp: self.exp,
        }
    }
}

impl Add for WideFloat {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        if !self.is_finite() || !rhs.is_finite() {
            return Self {
                mant: DoubleDouble::from(self.mant.rounded() + rhs.mant.rounded()),
                exp: 0,
            };
        }

        if self.is_zero() {
            return rhs;
        }

        if rhs.is_zero() {
            return self;
        }

        let (large, small) = if self.exp >= rhs.exp {
            (self, rhs)
        } else {
            (rhs, self)
        };
        let diff = large.exp.saturating_sub(small.exp);

        if diff > 120 {
            return large;
        }

        Self::normalize(large.mant + small.mant.shifted(-diff), large.exp)
    }
}

impl Sub for WideFloat {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self + (-rhs)
    }
}

impl Mul for WideFloat {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        if !self.is_finite() || !rhs.is_finite() {
            return Self {
                mant: DoubleDouble::from(self.mant.rounded() * rhs.mant.rounded()),
                exp: 0,
            };
        }

        if self.is_zero() || rhs.is_zero() {
            return Self::ZERO;
        }

        Self::normalize(self.mant * rhs.mant, self.exp.saturating_add(rhs.exp))
    }
}

impl Div for WideFloat {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Self) -> Self {
        if !self.is_finite() || !rhs.is_finite() || rhs.is_zero() {
            return Self {
                mant: DoubleDouble::from(self.mant.rounded() / rhs.mant.rounded()),
                exp: 0,
            };
        }

        if self.is_zero() {
            return Self::ZERO;
        }

        Self::normalize(self.mant / rhs.mant, self.exp.saturating_sub(rhs.exp))
    }
}

/// Mergeable Welford/Chan online descriptive statistics over a stream of
/// floating-point samples.
///
/// Tracks count, mean, sum of squared deviations (`m2`), sample and population
/// variance/standard deviation, minimum, and maximum in a single pass with
/// extended-range double-double internal state.
#[derive(Clone, Copy, Debug)]
pub struct OnlineStats<F: Float> {
    count: u64,
    mean: WideFloat,
    m2: WideFloat,
    min: F,
    max: F,
}

impl<F: Float> Default for OnlineStats<F> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<F: Float> OnlineStats<F> {
    /// Create an empty accumulator with zero samples.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean: WideFloat::ZERO,
            m2: WideFloat::ZERO,
            min: F::ZERO,
            max: F::ZERO,
        }
    }

    /// Number of samples accumulated.
    #[inline]
    #[must_use]
    pub const fn count(&self) -> u64 {
        self.count
    }

    /// Whether no samples have been pushed yet.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Push a single sample into the running statistics.
    #[inline]
    pub fn push(&mut self, value: F) {
        let vx = WideFloat::from_f64(value.to_f64());

        if self.count == 0 {
            self.count = 1;
            self.mean = vx;
            self.m2 = if value.is_finite() {
                WideFloat::ZERO
            } else {
                WideFloat::from_f64(f64::NAN)
            };
            self.min = value;
            self.max = value;

            return;
        }

        self.count += 1;
        let delta = vx - self.mean;
        let n = WideFloat::from_u64(self.count);

        self.mean = self.mean + delta / n;
        let delta2 = vx - self.mean;
        self.m2 = self.m2 + delta * delta2;

        if value.is_nan() || self.min.is_nan() {
            self.min = F::NAN;
            self.max = F::NAN;
        } else {
            if value < self.min {
                self.min = value;
            }

            if value > self.max {
                self.max = value;
            }
        }
    }

    /// Combine another [`OnlineStats`] accumulator into this one using Chan's
    /// parallel merge recurrence.
    pub fn merge(&mut self, other: Self) {
        if other.count == 0 {
            return;
        }

        if self.count == 0 {
            *self = other;
            return;
        }

        let n_a = WideFloat::from_u64(self.count);
        let n_b = WideFloat::from_u64(other.count);
        let total = self.count.saturating_add(other.count);
        let n = n_a + n_b;
        let delta = other.mean - self.mean;

        self.mean = self.mean + delta * (n_b / n);
        self.m2 = self.m2 + other.m2 + delta * delta * (n_a * n_b / n);
        self.count = total;

        if self.min.is_nan() || other.min.is_nan() {
            self.min = F::NAN;
            self.max = F::NAN;
        } else {
            if other.min < self.min {
                self.min = other.min;
            }

            if other.max > self.max {
                self.max = other.max;
            }
        }
    }

    /// Sample mean, or `None` if no samples were pushed.
    #[inline]
    #[must_use]
    pub fn mean(&self) -> Option<F> {
        (self.count > 0).then(|| self.mean.to_float())
    }

    /// Sum of squared deviations `Σ (x_i - mean)^2`, rounded to `F`.
    ///
    /// Returns `0.0` when empty. Note that `m2` can overflow `F` on extreme-scale
    /// datasets even when [`std_dev`](Self::std_dev) remains finite.
    #[inline]
    #[must_use]
    pub fn m2(&self) -> F {
        self.m2.to_float()
    }

    /// Unbiased sample variance `m2 / (n - 1)`, or `None` when `count < 2`.
    #[inline]
    #[must_use]
    pub fn variance(&self) -> Option<F> {
        (self.count >= 2).then(|| (self.m2 / WideFloat::from_u64(self.count - 1)).to_float())
    }

    /// Population variance `m2 / n`, or `None` when empty.
    #[inline]
    #[must_use]
    pub fn population_variance(&self) -> Option<F> {
        (self.count > 0).then(|| (self.m2 / WideFloat::from_u64(self.count)).to_float())
    }

    /// Sample standard deviation `sqrt(m2 / (n - 1))`, computed in extended range
    /// before rounding to `F`. Returns `None` when `count < 2`.
    #[inline]
    #[must_use]
    pub fn std_dev(&self) -> Option<F> {
        (self.count >= 2).then(|| {
            (self.m2 / WideFloat::from_u64(self.count - 1))
                .sqrt()
                .to_float()
        })
    }

    /// Population standard deviation `sqrt(m2 / n)`, computed in extended range
    /// before rounding to `F`. Returns `None` when empty.
    #[inline]
    #[must_use]
    pub fn population_std_dev(&self) -> Option<F> {
        (self.count > 0).then(|| {
            (self.m2 / WideFloat::from_u64(self.count))
                .sqrt()
                .to_float()
        })
    }

    /// Minimum sample observed, or `None` when empty. Propagates `NaN` if any
    /// sample was `NaN`.
    #[inline]
    #[must_use]
    pub fn min(&self) -> Option<F> {
        (self.count > 0).then_some(self.min)
    }

    /// Maximum sample observed, or `None` when empty. Propagates `NaN` if any
    /// sample was `NaN`.
    #[inline]
    #[must_use]
    pub fn max(&self) -> Option<F> {
        (self.count > 0).then_some(self.max)
    }
}

impl<F: Float> Extend<F> for OnlineStats<F> {
    fn extend<I: IntoIterator<Item = F>>(&mut self, iter: I) {
        for value in iter {
            self.push(value);
        }
    }
}

impl<'a, F: Float> Extend<&'a F> for OnlineStats<F> {
    fn extend<I: IntoIterator<Item = &'a F>>(&mut self, iter: I) {
        for &value in iter {
            self.push(value);
        }
    }
}

impl<F: Float> FromIterator<F> for OnlineStats<F> {
    fn from_iter<I: IntoIterator<Item = F>>(iter: I) -> Self {
        let mut stats = Self::new();
        stats.extend(iter);
        stats
    }
}

impl<'a, F: Float> FromIterator<&'a F> for OnlineStats<F> {
    fn from_iter<I: IntoIterator<Item = &'a F>>(iter: I) -> Self {
        let mut stats = Self::new();
        stats.extend(iter);
        stats
    }
}

/// Mergeable Chan/Pébay online covariance and Pearson correlation over pairs
/// `(x, y)` of floating-point samples.
///
/// Uses extended-range double-double internal state so extreme scales and large
/// constant offsets preserve full precision in variance, covariance, and
/// correlation.
#[derive(Clone, Copy, Debug)]
pub struct OnlineCovariance<F: Float> {
    count: u64,
    mean_x: WideFloat,
    mean_y: WideFloat,
    m2_x: WideFloat,
    m2_y: WideFloat,
    c_xy: WideFloat,
    _marker: core::marker::PhantomData<F>,
}

impl<F: Float> Default for OnlineCovariance<F> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<F: Float> OnlineCovariance<F> {
    /// Create an empty covariance accumulator with zero pairs.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean_x: WideFloat::ZERO,
            mean_y: WideFloat::ZERO,
            m2_x: WideFloat::ZERO,
            m2_y: WideFloat::ZERO,
            c_xy: WideFloat::ZERO,
            _marker: core::marker::PhantomData,
        }
    }

    /// Number of `(x, y)` pairs accumulated.
    #[inline]
    #[must_use]
    pub const fn count(&self) -> u64 {
        self.count
    }

    /// Whether no pairs have been pushed yet.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Push a single `(x, y)` sample pair.
    #[inline]
    pub fn push(&mut self, x: F, y: F) {
        let vx = WideFloat::from_f64(x.to_f64());
        let vy = WideFloat::from_f64(y.to_f64());

        if self.count == 0 {
            self.count = 1;
            self.mean_x = vx;
            self.mean_y = vy;
            self.m2_x = if x.is_finite() {
                WideFloat::ZERO
            } else {
                WideFloat::from_f64(f64::NAN)
            };
            self.m2_y = if y.is_finite() {
                WideFloat::ZERO
            } else {
                WideFloat::from_f64(f64::NAN)
            };
            self.c_xy = if x.is_finite() && y.is_finite() {
                WideFloat::ZERO
            } else {
                WideFloat::from_f64(f64::NAN)
            };

            return;
        }

        self.count += 1;
        let n = WideFloat::from_u64(self.count);
        let dx = vx - self.mean_x;
        let dy = vy - self.mean_y;

        self.mean_x = self.mean_x + dx / n;
        self.mean_y = self.mean_y + dy / n;

        let dx2 = vx - self.mean_x;
        let dy2 = vy - self.mean_y;

        self.m2_x = self.m2_x + dx * dx2;
        self.m2_y = self.m2_y + dy * dy2;
        self.c_xy = self.c_xy + dx * dy2;
    }

    /// Combine another [`OnlineCovariance`] accumulator into this one using
    /// Pébay's pairwise merge recurrence.
    pub fn merge(&mut self, other: Self) {
        if other.count == 0 {
            return;
        }

        if self.count == 0 {
            *self = other;
            return;
        }

        let n_a = WideFloat::from_u64(self.count);
        let n_b = WideFloat::from_u64(other.count);
        let total = self.count.saturating_add(other.count);
        let n = n_a + n_b;
        let dx = other.mean_x - self.mean_x;
        let dy = other.mean_y - self.mean_y;
        let weight = n_a * n_b / n;

        self.mean_x = self.mean_x + dx * (n_b / n);
        self.mean_y = self.mean_y + dy * (n_b / n);
        self.m2_x = self.m2_x + other.m2_x + dx * dx * weight;
        self.m2_y = self.m2_y + other.m2_y + dy * dy * weight;
        self.c_xy = self.c_xy + other.c_xy + dx * dy * weight;
        self.count = total;
    }

    /// Mean of the `x` coordinates, or `None` when empty.
    #[inline]
    #[must_use]
    pub fn mean_x(&self) -> Option<F> {
        (self.count > 0).then(|| self.mean_x.to_float())
    }

    /// Mean of the `y` coordinates, or `None` when empty.
    #[inline]
    #[must_use]
    pub fn mean_y(&self) -> Option<F> {
        (self.count > 0).then(|| self.mean_y.to_float())
    }

    /// Unbiased sample variance of `x`, or `None` when `count < 2`.
    #[inline]
    #[must_use]
    pub fn variance_x(&self) -> Option<F> {
        (self.count >= 2).then(|| (self.m2_x / WideFloat::from_u64(self.count - 1)).to_float())
    }

    /// Unbiased sample variance of `y`, or `None` when `count < 2`.
    #[inline]
    #[must_use]
    pub fn variance_y(&self) -> Option<F> {
        (self.count >= 2).then(|| (self.m2_y / WideFloat::from_u64(self.count - 1)).to_float())
    }

    /// Unbiased sample covariance `c_xy / (n - 1)`, or `None` when `count < 2`.
    #[inline]
    #[must_use]
    pub fn covariance(&self) -> Option<F> {
        (self.count >= 2).then(|| (self.c_xy / WideFloat::from_u64(self.count - 1)).to_float())
    }

    /// Population covariance `c_xy / n`, or `None` when empty.
    #[inline]
    #[must_use]
    pub fn population_covariance(&self) -> Option<F> {
        (self.count > 0).then(|| (self.c_xy / WideFloat::from_u64(self.count)).to_float())
    }

    /// Pearson correlation coefficient `c_xy / sqrt(m2_x * m2_y)` in `[-1, 1]`.
    ///
    /// Returns `None` when `count < 2` or either variable has zero variance.
    /// Computes the normalization in extended range so extreme-scale inputs
    /// retain full precision without overflow or underflow.
    #[inline]
    #[must_use]
    pub fn correlation(&self) -> Option<F> {
        if self.count < 2 {
            return None;
        }

        if !self.c_xy.is_finite() || !self.m2_x.is_finite() || !self.m2_y.is_finite() {
            return Some(F::NAN);
        }

        if self.m2_x.is_zero() || self.m2_y.is_zero() {
            return None;
        }

        let denom = self.m2_x.sqrt() * self.m2_y.sqrt();
        let r: F = (self.c_xy / denom).to_float();

        Some(if r.is_nan() {
            r
        } else {
            r.clamp(-F::ONE, F::ONE)
        })
    }
}

impl<F: Float> Extend<(F, F)> for OnlineCovariance<F> {
    fn extend<I: IntoIterator<Item = (F, F)>>(&mut self, iter: I) {
        for (x, y) in iter {
            self.push(x, y);
        }
    }
}

impl<F: Float> FromIterator<(F, F)> for OnlineCovariance<F> {
    fn from_iter<I: IntoIterator<Item = (F, F)>>(iter: I) -> Self {
        let mut cov = Self::new();
        cov.extend(iter);
        cov
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(not(feature = "std"))]
    use std::vec::Vec;

    #[test]
    fn empty_and_single_sample_behavior() {
        let empty = OnlineStats::<f64>::new();

        assert!(empty.is_empty());
        assert_eq!(empty.count(), 0);
        assert_eq!(empty.mean(), None);
        assert_eq!(empty.variance(), None);
        assert_eq!(empty.population_variance(), None);
        assert_eq!(empty.std_dev(), None);
        assert_eq!(empty.population_std_dev(), None);
        assert_eq!(empty.min(), None);
        assert_eq!(empty.max(), None);
        assert_eq!(empty.m2(), 0.0);

        let one: OnlineStats<f64> = [42.0].into_iter().collect();

        assert_eq!(one.count(), 1);
        assert_eq!(one.mean(), Some(42.0));
        assert_eq!(one.variance(), None);
        assert_eq!(one.std_dev(), None);
        assert_eq!(one.population_variance(), Some(0.0));
        assert_eq!(one.population_std_dev(), Some(0.0));
        assert_eq!(one.min(), Some(42.0));
        assert_eq!(one.max(), Some(42.0));
    }

    #[test]
    fn large_constant_offset_and_extreme_scale_remain_accurate() {
        // Large constant offset: 1e9 + [1, 2, 3]
        let offset = 1e9_f64;
        let stats: OnlineStats<f64> = [offset + 1.0, offset + 2.0, offset + 3.0]
            .into_iter()
            .collect();

        assert_eq!(stats.count(), 3);
        assert_eq!(stats.mean(), Some(offset + 2.0));
        assert_eq!(stats.m2(), 2.0);
        assert_eq!(stats.variance(), Some(1.0));
        assert!((stats.population_variance().unwrap() - 2.0 / 3.0).abs() <= f64::EPSILON);
        assert_eq!(stats.std_dev(), Some(1.0));
        assert_eq!(stats.min(), Some(offset + 1.0));
        assert_eq!(stats.max(), Some(offset + 3.0));

        // Even 1e15 offset retains full variance precision!
        let huge_offset = 1e15_f64;
        let stats2: OnlineStats<f64> = [huge_offset + 1.0, huge_offset + 2.0, huge_offset + 3.0]
            .into_iter()
            .collect();

        assert_eq!(stats2.variance(), Some(1.0));
        assert_eq!(stats2.std_dev(), Some(1.0));

        // Extreme scale: 1e200 * [1, 2, 3] would overflow m2 in f64, yet std_dev is exact!
        let scale = 1e200_f64;
        let big: OnlineStats<f64> = [1.0 * scale, 2.0 * scale, 3.0 * scale]
            .into_iter()
            .collect();

        assert_eq!(big.mean(), Some(2.0 * scale));
        assert!((big.std_dev().unwrap() - scale).abs() <= 2.0 * scale * f64::EPSILON);
        assert!(
            (big.population_std_dev().unwrap() - scale * (2.0_f64 / 3.0).sqrt()).abs()
                <= 2.0 * scale * f64::EPSILON
        );

        // Tiny scale: 1e-200 * [1, 2, 3] would underflow m2 to 0 in f64, yet std_dev is exact!
        let tiny = 1e-200_f64;
        let small: OnlineStats<f64> = [1.0 * tiny, 2.0 * tiny, 3.0 * tiny].into_iter().collect();

        assert_eq!(small.mean(), Some(2.0 * tiny));
        assert!((small.std_dev().unwrap() - tiny).abs() <= 2.0 * tiny * f64::EPSILON);

        // f32 support with large offset
        let stats32: OnlineStats<f32> = [1e6_f32 + 1.0, 1e6 + 2.0, 1e6 + 3.0].into_iter().collect();

        assert_eq!(stats32.variance(), Some(1.0_f32));
        assert_eq!(stats32.std_dev(), Some(1.0_f32));
    }

    #[test]
    fn parallel_chunk_merges_match_single_pass() {
        let data: Vec<f64> = (0..1000)
            .map(|i| 1e12 + (i as f64) * 0.37 - ((i * i) % 97) as f64)
            .collect();

        let single: OnlineStats<f64> = data.iter().copied().collect();
        let mut merged = OnlineStats::<f64>::new();

        for chunk in data.chunks(37) {
            let part: OnlineStats<f64> = chunk.iter().copied().collect();
            merged.merge(part);
        }

        assert_eq!(merged.count(), single.count());
        assert_eq!(merged.min(), single.min());
        assert_eq!(merged.max(), single.max());
        assert!((merged.mean().unwrap() - single.mean().unwrap()).abs() <= 1e-12);
        assert!(
            (merged.variance().unwrap() - single.variance().unwrap()).abs()
                <= 4.0 * single.variance().unwrap() * f64::EPSILON
        );
        assert!(
            (merged.std_dev().unwrap() - single.std_dev().unwrap()).abs()
                <= 4.0 * single.std_dev().unwrap() * f64::EPSILON
        );

        // Merging with empty on either side is an identity.
        let mut from_empty = OnlineStats::<f64>::new();

        from_empty.merge(single);
        assert_eq!(from_empty.variance(), single.variance());

        from_empty.merge(OnlineStats::new());
        assert_eq!(from_empty.variance(), single.variance());
    }

    #[test]
    fn nan_propagates_through_stats() {
        let mut s = OnlineStats::<f64>::new();
        s.extend([1.0, f64::NAN, 3.0]);

        assert!(s.mean().unwrap().is_nan());
        assert!(s.variance().unwrap().is_nan());
        assert!(s.min().unwrap().is_nan());
        assert!(s.max().unwrap().is_nan());
    }

    #[test]
    fn online_covariance_and_correlation_with_offsets_extreme_scales_and_merges() {
        // Perfect linear correlation with large offset and extreme scale
        let xs = [1e200_f64, 2e200, 3e200, 4e200];
        let ys = [-2e200_f64, -4e200, -6e200, -8e200];
        let cov_big: OnlineCovariance<f64> = xs.into_iter().zip(ys).collect();

        assert_eq!(cov_big.correlation(), Some(-1.0));

        // Zero-variance constant variable yields None for correlation
        let flat: OnlineCovariance<f64> = [(1.0_f64, 5.0), (2.0, 5.0), (3.0, 5.0)]
            .into_iter()
            .collect();

        assert_eq!(flat.covariance(), Some(0.0));
        assert_eq!(flat.correlation(), None);

        // General dataset comparing merged chunks against single-pass and analytical reference
        let pairs: Vec<(f64, f64)> = (0..500)
            .map(|i| {
                let t = i as f64;
                (
                    1e9 + t * 0.5,
                    2e9 + 1.25 * t + ((i % 7) as f64 - 3.0) * 10.0,
                )
            })
            .collect();

        let single: OnlineCovariance<f64> = pairs.iter().copied().collect();
        let mut merged = OnlineCovariance::<f64>::new();

        for chunk in pairs.chunks(29) {
            let part: OnlineCovariance<f64> = chunk.iter().copied().collect();
            merged.merge(part);
        }

        assert_eq!(merged.count(), single.count());
        assert!((merged.mean_x().unwrap() - single.mean_x().unwrap()).abs() <= 1e-12);
        assert!((merged.mean_y().unwrap() - single.mean_y().unwrap()).abs() <= 1e-12);
        assert!(
            (merged.variance_x().unwrap() - single.variance_x().unwrap()).abs()
                <= 4.0 * single.variance_x().unwrap() * f64::EPSILON
        );
        assert!(
            (merged.variance_y().unwrap() - single.variance_y().unwrap()).abs()
                <= 4.0 * single.variance_y().unwrap() * f64::EPSILON
        );
        assert!(
            (merged.covariance().unwrap() - single.covariance().unwrap()).abs()
                <= 4.0 * single.covariance().unwrap().abs() * f64::EPSILON
        );
        assert!(
            (merged.population_covariance().unwrap() - single.population_covariance().unwrap())
                .abs()
                <= 4.0 * single.population_covariance().unwrap().abs() * f64::EPSILON
        );
        assert!(
            (merged.correlation().unwrap() - single.correlation().unwrap()).abs()
                <= 4.0 * f64::EPSILON
        );

        // Check exact small example: (1, 2), (2, 4), (3, 5)
        // mean_x = 2, mean_y = 11/3
        // dx = [-1, 0, 1], dy = [-5/3, 1/3, 4/3]
        // c_xy = 5/3 + 0 + 4/3 = 3 -> sample cov = 3/2 = 1.5, pop cov = 1.0
        // m2_x = 2, m2_y = 25/9 + 1/9 + 16/9 = 42/9 = 14/3
        // corr = 3 / sqrt(28/3) = 3 * sqrt(3/28)
        let small: OnlineCovariance<f64> =
            [(1.0, 2.0), (2.0, 4.0), (3.0, 5.0)].into_iter().collect();
        let expected_r = 3.0 / (28.0_f64 / 3.0).sqrt();

        assert_eq!(small.covariance(), Some(1.5));
        assert_eq!(small.population_covariance(), Some(1.0));
        assert!((small.correlation().unwrap() - expected_r).abs() <= 2.0 * f64::EPSILON);
    }
}

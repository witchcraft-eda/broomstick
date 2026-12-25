use broomstick_core::{
    Float, Scaled,
    compensated::{DoubleDouble, two_prod},
    scaled::decompose,
};

/// A second-order compensated sum with a separate exponent for each term.
///
/// A large cancellation can also occur in the first correction. The second
/// correction retains small residuals through that cancellation. The result
/// still depends on input order and is not guaranteed to be correctly rounded.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(deserialize = "F: Float + serde::Deserialize<'de>"))
)]
pub struct ScaledSum<F> {
    sum: Scaled<F>,
    correction: Scaled<F>,
    tail: Scaled<F>,
}

impl<F: Float> Default for ScaledSum<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: Float> ScaledSum<F> {
    /// Start with an empty sum of zero.
    pub fn new() -> Self {
        Self {
            sum: Scaled::new(F::ZERO),
            correction: Scaled::new(F::ZERO),
            tail: Scaled::new(F::ZERO),
        }
    }

    /// Add one extended-range term.
    pub fn add(&mut self, value: Scaled<F>) {
        let error = Self::accumulate(&mut self.sum, value);
        self.add_correction(error);
    }

    fn add_correction(&mut self, error: Scaled<F>) {
        if !error.is_zero() {
            let remainder = Self::accumulate(&mut self.correction, error);

            if !remainder.is_zero() {
                self.tail = self.tail.plus(remainder);
            }
        }
    }

    // Both words use the product's exponent before normalization. The low
    // word belongs in the correction even if the high word cancels the sum.
    fn add_parts(&mut self, hi: F, lo: F, exponent: i32) {
        self.add(Scaled::normalized(hi, exponent));

        if lo != F::ZERO && hi.is_finite() {
            self.add_correction(Scaled::normalized(lo, exponent));
        }
    }

    /// Accumulate the product and its rounding error with a shared exponent.
    pub fn add_product(&mut self, a: Scaled<F>, b: Scaled<F>) {
        let (a, ae) = a.into_parts();
        let (b, be) = b.into_parts();
        let (hi, lo) = two_prod(a, b);
        self.add_parts(hi, lo, ae.saturating_add(be));
    }

    // Keep a low word across successive multiplications. Round the two
    // parts to the accumulator precision only after the final factor.
    /// Accumulate the product of all factors with an extended exponent.
    #[inline]
    pub fn add_chain(&mut self, factors: &[F]) {
        let mut product = DoubleDouble::from(1.0);
        let mut exponent = 0_i32;

        for &factor in factors {
            let (fraction, shift) = decompose(factor.to_f64());
            exponent = exponent.saturating_add(shift);

            if !fraction.is_finite() || !product.rounded().is_finite() {
                // Preserve infinity and the indeterminate product 0 * infinity.
                product = DoubleDouble::from(product.rounded() * fraction);
                continue;
            }

            product *= DoubleDouble::from(fraction);

            // Both operands have magnitude below two, so one shift suffices.
            if product.rounded().abs() >= 2.0 {
                product = product.halved();
                exponent = exponent.saturating_add(1);
            }
        }

        let (hi, lo) = product.parts();
        self.add_parts(hi, lo, exponent);
    }

    // One Neumaier step, returning the part lost to rounding. Both operands
    // retain their own exponents when the smaller term is absorbed entirely.
    fn accumulate(sum: &mut Scaled<F>, value: Scaled<F>) -> Scaled<F> {
        let prev = *sum;
        *sum = prev.plus(value);

        if !sum.is_finite() || prev.is_zero() || value.is_zero() {
            return Scaled::new(F::ZERO);
        }

        let (large, small) = if prev.abs_greater_than(value) {
            (prev, value)
        } else {
            (value, prev)
        };

        large.plus(sum.negative()).plus(small)
    }

    /// Combine another extended-range compensated sum into this one.
    pub fn merge(&mut self, other: Self) {
        if !self.sum.is_finite() || !other.sum.is_finite() {
            self.sum = self.sum.plus(other.sum);
            self.correction = Scaled::new(F::ZERO);
            self.tail = Scaled::new(F::ZERO);
            return;
        }

        self.add(other.sum);
        self.add_correction(other.correction);

        if !other.tail.is_zero() {
            self.add_correction(other.tail);
        }
    }

    /// Combine the running sum and both corrections in extended range.
    pub fn total(self) -> Scaled<F> {
        self.sum.plus(self.correction).plus(self.tail)
    }
}

/// Multiply each array of factors, sum the products in extended range, then round to `F`.
///
/// Each product carries a rounding correction through all its factors.
/// An empty product contributes one. An empty iterator sums to zero.
pub fn sum_products<F: Float, const N: usize>(terms: impl IntoIterator<Item = [F; N]>) -> F {
    let mut sum = ScaledSum::new();

    for factors in terms {
        match factors.as_slice() {
            [] => sum.add(Scaled::new(F::ONE)),
            [x] => sum.add(Scaled::new(*x)),
            [a, b] => sum.add_product(Scaled::new(*a), Scaled::new(*b)),
            _ => sum.add_chain(&factors),
        }
    }

    sum.total().rounded()
}

/// Compute a mean without overflowing the sum of finite samples. An empty input yields NaN.
pub fn scaled_mean(values: impl ExactSizeIterator<Item = f64>) -> f64 {
    let count = values.len() as f64;
    let mut sum = ScaledSum::new();

    for value in values {
        sum.add(Scaled::new(value));
    }

    sum.total().ratio(Scaled::new(count))
}

#[cfg(test)]
mod tests {
    use super::sum_products;
    use broomstick_core::scaled::scale_pow2;

    #[test]
    fn products_keep_range_until_the_final_rounding() {
        assert_eq!(
            sum_products([[
                scale_pow2(1.0, -1000),
                scale_pow2(1.0, -1000),
                scale_pow2(1.0, 1000),
                scale_pow2(1.0, 900),
            ]]),
            scale_pow2(1.0, -100)
        );
        assert_eq!(
            sum_products([[
                scale_pow2(1.0, 1000),
                scale_pow2(1.0, 1000),
                scale_pow2(1.0, -1000),
                scale_pow2(1.0, -900),
            ]]),
            scale_pow2(1.0, 100)
        );
        assert_eq!(
            sum_products([[
                scale_pow2(1.0, -100) as f32,
                scale_pow2(1.0, -100) as f32,
                scale_pow2(1.0, 100) as f32,
                scale_pow2(1.0, 90) as f32,
            ]]),
            scale_pow2(1.0, -10) as f32
        );
    }

    #[test]
    fn compensation_survives_extreme_cancellation_in_every_order() {
        macro_rules! check {
            ($f:ident) => {
                let tiny = $f::from_bits(1);
                let mut terms = [[$f::MAX, $f::MAX], [tiny, 1.0], [-$f::MAX, $f::MAX]];

                for _ in 0..3 {
                    assert_eq!(sum_products(terms), tiny);

                    let mut reversed = terms;
                    reversed.reverse();
                    assert_eq!(sum_products(reversed), tiny);

                    terms.rotate_left(1);
                }
            };
        }

        check!(f32);
        check!(f64);
    }
}

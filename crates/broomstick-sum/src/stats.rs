use broomstick_core::scaled::{decompose, scale_pow2};
use broomstick_core::{Arithmetic, Float, Scaled, Zero};

use crate::{BlockedNeumaier, ScaledSum, SumAlgorithm};

/// Transform and sum without a temporary buffer. Four independent lanes are
/// merged in the same order as the blocked SIMD reduction.
pub fn sum_mapped<T, F: Float>(values: &[T], map: impl FnMut(T) -> F) -> F
where
    T: Copy,
{
    BlockedNeumaier::sum(values.iter().copied().map(map))
}

/// Root mean square with power-of-two scaling and blocked compensation.
/// Returns None for no samples. NaN takes precedence over infinity.
#[doc(alias = "root_mean_square")]
pub fn rms<F: Float>(values: impl ExactSizeIterator<Item = F> + Clone) -> Option<F> {
    let n = values.len();

    if n == 0 {
        return None;
    }

    let mut max = F::ZERO;

    for v in values.clone() {
        if v.is_nan() {
            return Some(v);
        }

        max = max.max(v.abs());
    }

    if max == F::ZERO || !max.is_finite() {
        return Some(max);
    }

    // Keep the scale and its reciprocal normal even at the ends of binary64.
    let (_, exponent) = decompose(max.to_f64());
    let limit = f64::MAX_EXP - 2;
    let scale = scale_pow2(1., exponent.clamp(-limit, limit));

    let total = BlockedNeumaier::sum(values.map(|v| {
        let q = v.to_f64() / scale;
        q * q
    }));

    Some(F::from_f64(
        scale * broomstick_core::Elementary::sqrt(total / n as f64),
    ))
}

/// Extended Euclidean norm of values divided by their respective scales.
/// Supply one positive finite scale for each sample. A NaN component or scale
/// (including indeterminate `0 / 0` or `∞ / ∞`) takes precedence over infinity
/// regardless of input order.
pub fn scaled_norm<T: Arithmetic>(
    samples: impl IntoIterator<Item = (T, T::Real)>,
) -> Scaled<T::Real> {
    let mut sum_sq = ScaledSum::<T::Real>::new();
    let mut has_inf = false;

    for (x, scale) in samples {
        let (re, im) = (x.real(), x.imag());

        if re.is_nan() || im.is_nan() || scale.is_nan() {
            return Scaled::new(T::Real::NAN);
        }

        if scale == T::Real::ZERO {
            if re == T::Real::ZERO && im == T::Real::ZERO {
                return Scaled::new(T::Real::NAN);
            }

            has_inf = true;
            continue;
        }

        if scale.is_infinite() {
            if re.is_infinite() || im.is_infinite() {
                return Scaled::new(T::Real::NAN);
            }

            continue;
        }

        if re.is_infinite() || im.is_infinite() {
            has_inf = true;
            continue;
        }

        if has_inf {
            continue;
        }

        let divisor = Scaled::new(scale);

        for component in [re, im] {
            if component != T::Real::ZERO {
                let ratio = Scaled::new(component).quotient(divisor);
                sum_sq.add_product(ratio, ratio);
            }
        }
    }

    if has_inf {
        Scaled::new(T::Real::INFINITY)
    } else {
        sum_sq.total().sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extreme_values() {
        for value in [f64::MAX, f64::from_bits(1)] {
            assert_eq!(rms([value, -value].into_iter()), Some(value));
        }

        assert_eq!(rms(std::iter::empty::<f32>()), None);
        assert!(rms([f32::INFINITY, f32::NAN].into_iter()).unwrap().is_nan());
        assert_eq!(scaled_norm([(3., 1.), (8., 2.)]).rounded(), 5.);

        for [a, b] in [[f64::INFINITY, f64::NAN], [f64::NAN, f64::INFINITY]] {
            assert!(scaled_norm([(a, 1.), (b, 1.)]).rounded().is_nan());
        }
    }

    #[test]
    fn scaled_norm_preserves_nan_over_infinity_and_extended_range() {
        // NaN scale, 0/0, and Inf/Inf must beat an earlier or later infinity.
        for bad in [
            (1.0_f64, f64::NAN),
            (0.0, 0.0),
            (f64::INFINITY, f64::INFINITY),
        ] {
            assert!(scaled_norm([(f64::INFINITY, 1.0), bad]).rounded().is_nan());
            assert!(scaled_norm([bad, (f64::INFINITY, 1.0)]).rounded().is_nan());
        }

        // Nonzero finite divided by zero is infinite (real imag = 0 must not produce 0/0).
        assert_eq!(scaled_norm([(3.0_f64, 0.0)]).rounded(), f64::INFINITY);

        // Finite divided by infinity contributes zero.
        assert_eq!(scaled_norm([(3.0_f64, f64::INFINITY)]).rounded(), 0.0);

        // Empty iterator returns positive zero.
        assert_eq!(
            scaled_norm(std::iter::empty::<(f64, f64)>())
                .rounded()
                .to_bits(),
            0
        );

        // Extreme ratios stay finite in Scaled without premature rounding.
        let huge = scaled_norm([(f64::MAX, f64::from_bits(1)), (f64::MAX, f64::from_bits(1))]);
        let expected = Scaled::new(f64::MAX)
            .quotient(Scaled::new(f64::from_bits(1)))
            .product(Scaled::new(2.0_f64.sqrt()));

        assert!(huge.is_finite());
        assert!((huge.ratio(expected) - 1.0).abs() <= 2.0 * f64::EPSILON);

        // Long sum of identical terms avoids O(N*eps) sequential hypot drift.
        let n = 10_000_usize;
        let norm = scaled_norm(std::iter::repeat_n((1.0_f64, 3.0), n)).rounded();
        let exact = (n as f64).sqrt() / 3.0;

        assert!((norm - exact).abs() <= 2.0 * exact * f64::EPSILON);
    }
}

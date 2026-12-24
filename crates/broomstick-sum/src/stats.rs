use broomstick_core::scaled::{decompose, scale_pow2};
use broomstick_core::{Arithmetic, Float, Scaled, Zero};

use crate::{BlockedNeumaier, SumAlgorithm};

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

    let total = BlockedNeumaier::sum(values.map(|v| (v.to_f64() / scale).powi(2)));

    Some(F::from_f64(scale * (total / n as f64).sqrt()))
}

/// Extended Euclidean norm of values divided by their respective scales.
/// Supply one positive finite scale for each sample. A NaN component
/// takes precedence over infinity regardless of input order.
pub fn scaled_norm<T: Arithmetic>(
    samples: impl IntoIterator<Item = (T, T::Real)>,
) -> Scaled<T::Real> {
    let mut norm = Scaled::new(T::Real::ZERO);

    for (x, scale) in samples {
        for component in [x.real(), x.imag()] {
            if component.is_nan() {
                return Scaled::new(component);
            }

            norm = norm.hypot(Scaled::new(component).quotient(Scaled::new(scale)));
        }
    }

    norm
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
}

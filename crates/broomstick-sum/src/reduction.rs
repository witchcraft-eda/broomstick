//! Allocation-free reductions shared by dense and iterative solvers.

use broomstick_core::{Arithmetic, Elementary, Float, Magnitude, Scaled, Zero};

use crate::{
    Accumulable, LengthMismatch, Neumaier, ProductAccumulator, ProductElement, ScaledSum,
    SumAlgorithm, SumExt,
};

/// Sum a slice with Neumaier compensation for each floating-point component.
///
/// Empty slices give zero. Integer components use ordinary addition.
///
/// # Panics
///
/// Integer addition can panic when overflow checks are enabled.
#[inline]
pub fn sum<T: Accumulable>(values: &[T]) -> T::Total {
    values.iter().sum_with::<Neumaier>()
}

/// Compensated inner product, conjugating the left input for complex values.
///
/// Retains product and summation rounding residuals in working precision, though
/// individual products can still overflow. For an extended exponent range use
/// [`hermitian_sum`] with [`Accuracy::Extended`].
///
/// # Errors
///
/// Returns [`LengthMismatch`] before multiplying if the lengths differ.
#[inline]
#[doc(alias = "inner_product")]
pub fn dot<T: ProductElement>(left: &[T], right: &[T]) -> Result<T, LengthMismatch> {
    LengthMismatch::check(left.len(), right.len())?;

    let pairs = left.iter().copied().zip(right.iter().copied());
    Ok(hermitian_sum(pairs, Accuracy::Compensated))
}

/// Euclidean length of a real or complex slice, using two passes and no allocation.
///
/// Scaling by the largest component protects the sum of squares. An empty
/// slice gives zero and NaN takes precedence over infinity.
#[inline]
#[doc(alias = "l2_norm")]
pub fn norm<T: Arithmetic>(values: &[T]) -> T::Real {
    norm2(|| values.iter().copied(), Accuracy::Compensated)
}

/// Accuracy of the accumulation. All norm modes scale by the maximum component.
///
/// Use [`Self::Compensated`] to retain small terms in a long sum. Choose
/// [`Self::Extended`] when individual products can overflow before they
/// cancel. Both reductions below use fixed-size working storage.
///
/// # Examples
///
/// ```
#[cfg_attr(
    any(doc, doctest),
    doc = "use broomstick_sum::{Accuracy, hermitian_sum};"
)]
#[cfg_attr(
    not(any(doc, doctest)),
    doc = "use broomstick::sum::{Accuracy, hermitian_sum};"
)]
///
/// let terms = [(1e16_f64, 1.), (1., 1.), (-1e16, 1.)];
/// assert_eq!(hermitian_sum(terms, Accuracy::Fast), 0.);
/// assert_eq!(hermitian_sum(terms, Accuracy::Compensated), 1.);
///
/// let wide = [(f64::MAX, 2.), (3., 1.), (f64::MAX, -2.)];
/// assert_eq!(hermitian_sum(wide, Accuracy::Extended), 3.);
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Accuracy {
    /// Ordinary working precision with fused multiply-add.
    Fast,
    /// Correct product and summation error in working precision. Products can still overflow.
    Compensated,
    /// Use extended exponents for products and round after accumulation.
    Extended,
}

#[inline]
fn add_compensated_product<R: Float>(
    state: &mut <Neumaier as SumAlgorithm>::State<R>,
    a: R,
    b: R,
) {
    let product = a * b;
    Neumaier::add(state, product);

    if product.is_finite() && product != R::ZERO {
        Neumaier::add(state, a.mul_add(b, -product));
    }
}

/// Sum conjugate products of already paired entries. The caller checks shapes.
pub fn hermitian_sum<T: ProductElement>(
    pairs: impl IntoIterator<Item = (T, T)>,
    accuracy: Accuracy,
) -> T {
    match accuracy {
        Accuracy::Fast => pairs
            .into_iter()
            .fold(T::ZERO, |s, (x, y)| x.conj().mul_add(y, s)),
        Accuracy::Compensated => {
            let mut r = Neumaier::start();
            let mut i = Neumaier::start();

            for (x, y) in pairs {
                if x.is_finite() && y.is_finite() {
                    let (xr, xi) = (x.real(), x.imag());
                    let (yr, yi) = (y.real(), y.imag());

                    add_compensated_product(&mut r, xr, yr);

                    if xi != T::Real::ZERO || yi != T::Real::ZERO {
                        add_compensated_product(&mut r, xi, yi);
                        add_compensated_product(&mut i, xr, yi);
                        add_compensated_product(&mut i, -xi, yr);
                    }
                } else {
                    let v = x.conj() * y;
                    Neumaier::add(&mut r, v.real());
                    Neumaier::add(&mut i, v.imag());
                }
            }

            T::from_parts(Neumaier::total(r), Neumaier::total(i))
        }
        Accuracy::Extended => {
            let mut sum = ProductAccumulator::new();

            for (x, y) in pairs {
                sum.add_product(x.conj(), y);
            }

            sum.rounded()
        }
    }
}

/// Euclidean norm. Supply a repeatable iterator factory for the two passes.
/// A NaN component takes precedence over infinity regardless of input order.
pub fn norm2<T: Arithmetic, I: Iterator<Item = T>>(
    values: impl Fn() -> I,
    accuracy: Accuracy,
) -> T::Real {
    let (scale, norm) = norm_parts(values, accuracy);
    scale * norm
}

pub(crate) fn norm_parts<T: Arithmetic, I: Iterator<Item = T>>(
    values: impl Fn() -> I,
    accuracy: Accuracy,
) -> (T::Real, T::Real) {
    let mut scale = T::Real::ZERO;

    for x in values() {
        for v in [x.real(), x.imag()] {
            if v.is_nan() {
                return (v, v);
            }

            scale = scale.max(v.abs());
        }
    }

    if scale == T::Real::ZERO || !scale.is_finite() {
        return (scale, T::Real::from_f64(1.));
    }

    let components = values()
        .flat_map(|x| [x.real(), x.imag()])
        .map(|v| v / scale);
    let sum = match accuracy {
        Accuracy::Fast => components.fold(T::Real::ZERO, |s, v| v.mul_add(v, s)),
        Accuracy::Compensated => Neumaier::sum(components.map(|v| v * v)),
        Accuracy::Extended => {
            let mut sum = ScaledSum::new();

            for v in components {
                if v != T::Real::ZERO {
                    let v = Scaled::new(v);
                    sum.add_product(v, v);
                }
            }

            sum.total().rounded()
        }
    };

    (scale, sum.sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policies() {
        for policy in [Accuracy::Fast, Accuracy::Compensated, Accuracy::Extended] {
            assert!(norm2(|| [f64::INFINITY, f64::NAN].into_iter(), policy).is_nan());
            assert_eq!(norm2(|| [3.0_f64, 4.0].into_iter(), policy), 5.0);
            assert_eq!(
                norm2(|| [f64::from_bits(1)].into_iter(), policy),
                f64::from_bits(1)
            );
        }

        let terms = [(1e16f64, 1.), (1., 1.), (-1e16, 1.)];

        assert_eq!(hermitian_sum(terms, Accuracy::Compensated), 1.);
        assert_eq!(
            hermitian_sum([(f64::MAX, 2.), (-f64::MAX, 2.)], Accuracy::Extended),
            0.
        );

        // Accuracy::Compensated retains FMA product residuals (Dot2) in both precisions.
        let e64 = f64::EPSILON;
        assert_eq!(
            dot(&[1.0 + e64, 1.0], &[1.0 - e64, -1.0]).unwrap(),
            -e64 * e64
        );
        let e32 = f32::EPSILON;
        assert_eq!(
            dot(&[1.0 + e32, 1.0], &[1.0 - e32, -1.0]).unwrap(),
            -e32 * e32
        );

        // Overflowing and infinite products preserve signed infinity instead of turning into NaN.
        assert_eq!(
            hermitian_sum([(f64::MAX, 2.0)], Accuracy::Compensated),
            f64::INFINITY
        );
        assert_eq!(
            hermitian_sum([(1.0, f64::INFINITY)], Accuracy::Compensated),
            f64::INFINITY
        );
    }
}

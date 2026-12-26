#![cfg_attr(not(feature = "std"), no_std)]
#![deny(missing_docs)]
#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

#[cfg(all(test, not(feature = "std")))]
extern crate std;

mod accumulation;
mod exp2;
mod field;
mod float;
mod fmt;
mod ops;
mod power;
mod powi;
mod product;
mod scalar;
mod trig;

use core::iter::FusedIterator;
use core::ops::{Mul, Neg};

use broomstick_core::{One, Zero};
use broomstick_sum::LengthMismatch;

pub use broomstick_core::{
    Arithmetic, Conjugate, Coordinate, Elementary, Field, Float, Magnitude, Real,
};

/// Single-precision Cartesian complex number.
pub type Complex32 = Complex<f32>;

/// Double-precision Cartesian complex number.
pub type Complex64 = Complex<f64>;

/// A complex number with Cartesian components in C layout.
///
/// The real component precedes the imaginary component. For floating-point
/// values, `*` and `/` use scaled arithmetic at extreme magnitudes. Iterator
/// sums use [`Neumaier`](broomstick_sum::Neumaier) compensation on each component.
///
/// No ordering (`PartialOrd`/`Ord`) is implemented.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[must_use]
pub struct Complex<Q> {
    /// Real component.
    pub re: Q,

    /// Imaginary component.
    pub im: Q,
}

impl<Q> Complex<Q> {
    /// Create `re + im * i`.
    #[inline]
    pub const fn new(re: Q, im: Q) -> Self {
        Self { re, im }
    }

    /// Construct a value from Cartesian components, equivalent to [`Self::new`].
    #[inline]
    pub const fn from_cartesian(re: Q, im: Q) -> Self {
        Self::new(re, im)
    }

    /// Return the components in `[real, imaginary]` order.
    #[inline]
    #[must_use]
    pub fn into_parts(self) -> [Q; 2] {
        [self.re, self.im]
    }

    /// Transform the real component first, then the imaginary component.
    #[inline]
    pub fn map<R>(self, mut f: impl FnMut(Q) -> R) -> Complex<R> {
        Complex::from_cartesian(f(self.re), f(self.im))
    }
}

impl<Q> From<[Q; 2]> for Complex<Q> {
    fn from([re, im]: [Q; 2]) -> Self {
        Self::new(re, im)
    }
}

impl<Q> From<Complex<Q>> for [Q; 2] {
    fn from(value: Complex<Q>) -> Self {
        value.into_parts()
    }
}

impl<Q> From<(Q, Q)> for Complex<Q> {
    fn from((re, im): (Q, Q)) -> Self {
        Self::new(re, im)
    }
}

impl From<broomstick_core::special::ComplexF64> for Complex<f64> {
    #[inline]
    fn from(z: broomstick_core::special::ComplexF64) -> Self {
        Self::new(z.re, z.im)
    }
}

impl From<Complex<f64>> for broomstick_core::special::ComplexF64 {
    #[inline]
    fn from(z: Complex<f64>) -> Self {
        Self::new(z.re, z.im)
    }
}

impl<Q> From<Complex<Q>> for (Q, Q) {
    fn from(value: Complex<Q>) -> Self {
        (value.re, value.im)
    }
}

/// Scalar/quantity factor that scales a `Complex<Q>` componentwise on the right.
pub trait ComplexFactor: Copy {}

impl ComplexFactor for f32 {}
impl ComplexFactor for f64 {}

impl<Q: Coordinate> Complex<Q> {
    /// Create a purely real number with zero imaginary component.
    #[inline]
    pub fn from_real(re: Q) -> Self {
        Self::from_cartesian(re, Q::from_scalar(Q::Repr::ZERO))
    }

    /// Return the Euclidean length in the same units as the components.
    #[inline]
    pub fn magnitude(self) -> Q {
        Q::from_scalar(Q::Repr::from_f64(
            self.re
                .into_scalar()
                .to_f64()
                .hypot(self.im.into_scalar().to_f64()),
        ))
    }

    /// Return whether both components are finite.
    #[inline]
    pub fn is_finite(&self) -> bool {
        self.re.into_scalar().is_finite() && self.im.into_scalar().is_finite()
    }

    /// Return whether either component is NaN.
    #[inline]
    pub fn is_nan(&self) -> bool {
        self.re.into_scalar().is_nan() || self.im.into_scalar().is_nan()
    }

    /// Return whether either component is infinite, even if the other is NaN.
    #[inline]
    pub fn is_infinite(&self) -> bool {
        self.re.into_scalar().is_infinite() || self.im.into_scalar().is_infinite()
    }
}

impl<T: Zero> Complex<T> {
    /// Additive identity.
    pub const ZERO: Self = <Self as Zero>::ZERO;
}

impl<T> Complex<T>
where
    Self: One,
{
    /// Multiplicative identity.
    pub const ONE: Self = <Self as One>::ONE;
}

impl<Q: Zero> Zero for Complex<Q> {
    const ZERO: Self = Self::new(Q::ZERO, Q::ZERO);

    fn is_zero(&self) -> bool {
        self.re.is_zero() && self.im.is_zero()
    }
}

impl<Q: One + Zero> One for Complex<Q>
where
    Self: Mul<Output = Self>,
{
    const ONE: Self = Self::new(Q::ONE, Q::ZERO);

    fn is_one(&self) -> bool {
        self.re.is_one() && self.im.is_zero()
    }
}

impl<Q: Neg<Output = Q>> Complex<Q> {
    /// Negate the imaginary part, leaving the real part unchanged.
    #[inline]
    #[doc(alias = "conjugate")]
    pub fn conj(self) -> Self {
        Self::from_cartesian(self.re, -self.im)
    }
}

impl<Q: Coordinate> core::iter::Sum for Complex<Q> {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        use broomstick_sum::{Neumaier, SumAlgorithm};

        let mut re = Neumaier::start::<Q::Repr>();
        let mut im = Neumaier::start::<Q::Repr>();

        for item in iter {
            Neumaier::add(&mut re, item.re.into_scalar());
            Neumaier::add(&mut im, item.im.into_scalar());
        }

        Self::from_cartesian(
            Q::from_scalar(Neumaier::total(re)),
            Q::from_scalar(Neumaier::total(im)),
        )
    }
}

impl<'a, Q: Coordinate + 'a> core::iter::Sum<&'a Complex<Q>> for Complex<Q> {
    fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.copied().sum()
    }
}

impl<Q> core::iter::Product for Complex<Q>
where
    Self: One,
{
    fn product<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.reduce(Mul::mul).unwrap_or(Self::ONE)
    }
}

impl<'a, Q: Copy + 'a> core::iter::Product<&'a Complex<Q>> for Complex<Q>
where
    Self: One,
{
    fn product<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.copied().product()
    }
}

/// Zero-copy, safe iterator yielding [`Complex<Q>`] values from an even-length
/// interleaved `[re₀, im₀, re₁, im₁, …]` slice.
///
/// Returns `None` if `reals.len()` is odd. Requires no allocation and no
/// `unsafe` code.
#[inline]
pub fn from_interleaved_chunks<Q: Copy>(
    reals: &[Q],
) -> Option<
    impl ExactSizeIterator<Item = Complex<Q>> + DoubleEndedIterator + FusedIterator + Clone + '_,
> {
    let (pairs, rem) = reals.as_chunks::<2>();

    if !rem.is_empty() {
        return None;
    }

    Some(pairs.iter().map(|&[re, im]| Complex::new(re, im)))
}

/// Zero-copy, safe iterator yielding references to interleaved real and imaginary
/// components (`&re₀, &im₀, &re₁, &im₁, …`) from a complex slice without `unsafe`.
#[inline]
pub fn as_reals_iter<Q>(
    complex: &[Complex<Q>],
) -> impl ExactSizeIterator<Item = &Q> + DoubleEndedIterator + FusedIterator + Clone + '_ {
    InterleavedReals {
        slice: complex,
        front: 0,
        back: complex.len().saturating_mul(2),
    }
}

#[derive(Debug)]
struct InterleavedReals<'a, Q> {
    slice: &'a [Complex<Q>],
    front: usize,
    back: usize,
}

impl<Q> Clone for InterleavedReals<'_, Q> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            slice: self.slice,
            front: self.front,
            back: self.back,
        }
    }
}

impl<'a, Q> Iterator for InterleavedReals<'a, Q> {
    type Item = &'a Q;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }

        let idx = self.front;
        self.front += 1;
        let z = &self.slice[idx / 2];

        Some(if idx.is_multiple_of(2) { &z.re } else { &z.im })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.back - self.front;
        (len, Some(len))
    }
}

impl<Q> DoubleEndedIterator for InterleavedReals<'_, Q> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }

        self.back -= 1;
        let idx = self.back;
        let z = &self.slice[idx / 2];

        Some(if idx.is_multiple_of(2) { &z.re } else { &z.im })
    }
}

impl<Q> ExactSizeIterator for InterleavedReals<'_, Q> {}
impl<Q> FusedIterator for InterleavedReals<'_, Q> {}

/// Copy a complex slice into an interleaved `[re₀, im₀, …]` buffer without `unsafe`.
///
/// # Errors
///
/// Returns [`LengthMismatch`] when `dst.len() != 2 * complex.len()`, leaving `dst` untouched.
#[inline]
pub fn copy_to_interleaved<Q: Copy>(
    complex: &[Complex<Q>],
    dst: &mut [Q],
) -> Result<(), LengthMismatch> {
    let expected = complex.len().checked_mul(2).ok_or(LengthMismatch {
        expected: usize::MAX,
        actual: dst.len(),
    })?;

    LengthMismatch::check(expected, dst.len())?;

    let (dst_pairs, _) = dst.as_chunks_mut::<2>();

    for (z, out) in complex.iter().zip(dst_pairs) {
        *out = [z.re, z.im];
    }

    Ok(())
}

/// Copy an interleaved `[re₀, im₀, …]` buffer into a complex slice without `unsafe`.
///
/// # Errors
///
/// Returns [`LengthMismatch`] when `reals.len() != 2 * dst.len()`, leaving `dst` untouched.
#[inline]
pub fn copy_from_interleaved<Q: Copy>(
    reals: &[Q],
    dst: &mut [Complex<Q>],
) -> Result<(), LengthMismatch> {
    let expected = dst.len().checked_mul(2).ok_or(LengthMismatch {
        expected: usize::MAX,
        actual: reals.len(),
    })?;

    LengthMismatch::check(expected, reals.len())?;

    let (pairs, _) = reals.as_chunks::<2>();

    for (&[re, im], out) in pairs.iter().zip(dst.iter_mut()) {
        *out = Complex::new(re, im);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::format;

    use super::*;

    #[test]
    #[expect(
        clippy::op_ref,
        reason = "exercise the borrowed operator implementations"
    )]
    fn complex_new_display_assign_and_ref_ops() {
        const C0: Complex<f64> = Complex::new(3.0, -4.0);

        assert_eq!(C0, Complex::from_cartesian(3.0, -4.0));
        assert_eq!(format!("{C0}"), "3 - 4i");
        assert_eq!(format!("{C0:.2}"), "3.00 - 4.00i");
        assert_eq!(format!("{}", Complex::new(1.5, 2.25)), "1.5 + 2.25i");
        assert_eq!(format!("{}", Complex::new(2.0, -0.0_f64)), "2 + 0i");

        let a = Complex::new(3.0_f64, 4.0);
        let b = Complex::new(1.0_f64, -2.0);

        assert_eq!(&a + &b, Complex::new(4.0, 2.0));
        assert_eq!(&a - &b, Complex::new(2.0, 6.0));
        assert_eq!(&a * &b, Complex::new(11.0, -2.0));

        let q = (&a * &b) / &b;

        assert!((q.re - a.re).abs() < 1e-14 && (q.im - a.im).abs() < 1e-14);
        assert_eq!(-&a, Complex::new(-3.0, -4.0));

        let mut acc = a;
        acc *= b;

        assert_eq!(acc, Complex::new(11.0, -2.0));

        acc /= &b;

        assert!((acc.re - a.re).abs() < 1e-14 && (acc.im - a.im).abs() < 1e-14);
    }

    #[test]
    fn interleaved_helpers_round_trip_and_check_lengths() {
        let interleaved = [1.0_f64, 2.0, -3.0, 4.5, 0.0, -1.0];

        assert!(from_interleaved_chunks(&interleaved[..3]).is_none());

        let mut iter = from_interleaved_chunks(&interleaved).unwrap();

        assert_eq!(iter.len(), 3);
        assert_eq!(iter.next(), Some(Complex::new(1.0, 2.0)));
        assert_eq!(iter.next_back(), Some(Complex::new(0.0, -1.0)));
        assert_eq!(iter.next(), Some(Complex::new(-3.0, 4.5)));
        assert_eq!(iter.next(), None);

        let zs = [
            Complex::new(1.0_f64, 2.0),
            Complex::new(-3.0, 4.5),
            Complex::new(0.0, -1.0),
        ];
        let mut riter = as_reals_iter(&zs);

        assert_eq!(riter.len(), 6);
        assert_eq!(riter.next(), Some(&1.0));
        assert_eq!(riter.next_back(), Some(&-1.0));
        assert_eq!(riter.len(), 4);

        let mut buf = [0.0_f64; 6];
        copy_to_interleaved(&zs, &mut buf).unwrap();
        assert_eq!(buf, interleaved);

        let mut back = [Complex64::ZERO; 3];
        copy_from_interleaved(&buf, &mut back).unwrap();
        assert_eq!(back, zs);

        // Preflight atomicity on mismatch.
        let mut sentinel = [99.0_f64; 5];
        assert!(copy_to_interleaved(&zs, &mut sentinel).is_err());
        assert_eq!(sentinel, [99.0; 5]);

        let mut csentinel = [Complex::new(7.0, 8.0); 2];
        assert!(copy_from_interleaved(&buf, &mut csentinel).is_err());
        assert_eq!(csentinel, [Complex::new(7.0, 8.0); 2]);
    }
}

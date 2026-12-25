use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use super::{Complex, ComplexFactor, Coordinate};

impl<Q: Neg> Neg for Complex<Q> {
    type Output = Complex<Q::Output>;

    #[inline]
    fn neg(self) -> Self::Output {
        self.map(Neg::neg)
    }
}

impl<Q: Copy + Neg> Neg for &Complex<Q> {
    type Output = Complex<Q::Output>;

    #[inline]
    fn neg(self) -> Self::Output {
        (*self).neg()
    }
}

impl<Q: Add<R>, R> Add<Complex<R>> for Complex<Q> {
    type Output = Complex<Q::Output>;

    #[inline]
    fn add(self, rhs: Complex<R>) -> Self::Output {
        Complex::from_cartesian(self.re + rhs.re, self.im + rhs.im)
    }
}

impl<Q: Add<R>, R: Copy> Add<&Complex<R>> for Complex<Q> {
    type Output = Complex<Q::Output>;

    #[inline]
    fn add(self, rhs: &Complex<R>) -> Self::Output {
        self + *rhs
    }
}

impl<Q: Copy + Add<R>, R> Add<Complex<R>> for &Complex<Q> {
    type Output = Complex<Q::Output>;

    #[inline]
    fn add(self, rhs: Complex<R>) -> Self::Output {
        *self + rhs
    }
}

impl<Q: Copy + Add<R>, R: Copy> Add<&Complex<R>> for &Complex<Q> {
    type Output = Complex<Q::Output>;

    #[inline]
    fn add(self, rhs: &Complex<R>) -> Self::Output {
        *self + *rhs
    }
}

impl<Q: Sub<R>, R> Sub<Complex<R>> for Complex<Q> {
    type Output = Complex<Q::Output>;

    #[inline]
    fn sub(self, rhs: Complex<R>) -> Self::Output {
        Complex::from_cartesian(self.re - rhs.re, self.im - rhs.im)
    }
}

impl<Q: Sub<R>, R: Copy> Sub<&Complex<R>> for Complex<Q> {
    type Output = Complex<Q::Output>;

    #[inline]
    fn sub(self, rhs: &Complex<R>) -> Self::Output {
        self - *rhs
    }
}

impl<Q: Copy + Sub<R>, R> Sub<Complex<R>> for &Complex<Q> {
    type Output = Complex<Q::Output>;

    #[inline]
    fn sub(self, rhs: Complex<R>) -> Self::Output {
        *self - rhs
    }
}

impl<Q: Copy + Sub<R>, R: Copy> Sub<&Complex<R>> for &Complex<Q> {
    type Output = Complex<Q::Output>;

    #[inline]
    fn sub(self, rhs: &Complex<R>) -> Self::Output {
        *self - *rhs
    }
}

impl<Q: Mul<R>, R: ComplexFactor> Mul<R> for Complex<Q> {
    type Output = Complex<Q::Output>;

    #[inline]
    fn mul(self, rhs: R) -> Self::Output {
        self.map(|q| q * rhs)
    }
}

impl<Q: Copy + Mul<R>, R: ComplexFactor> Mul<R> for &Complex<Q> {
    type Output = Complex<Q::Output>;

    #[inline]
    fn mul(self, rhs: R) -> Self::Output {
        (*self).map(|q| q * rhs)
    }
}

impl<Q: Div<R>, R: ComplexFactor> Div<R> for Complex<Q> {
    type Output = Complex<Q::Output>;

    #[inline]
    fn div(self, rhs: R) -> Self::Output {
        self.map(|q| q / rhs)
    }
}

impl<Q: Copy + Div<R>, R: ComplexFactor> Div<R> for &Complex<Q> {
    type Output = Complex<Q::Output>;

    #[inline]
    fn div(self, rhs: R) -> Self::Output {
        (*self).map(|q| q / rhs)
    }
}

impl<Q, R> Mul<&Complex<R>> for Complex<Q>
where
    Q: Coordinate + Mul<R>,
    R: Coordinate<Repr = Q::Repr>,
    Q::Output: Coordinate<Repr = Q::Repr>,
{
    type Output = Complex<Q::Output>;

    #[inline]
    fn mul(self, rhs: &Complex<R>) -> Self::Output {
        self * *rhs
    }
}

impl<Q, R> Mul<Complex<R>> for &Complex<Q>
where
    Q: Coordinate + Mul<R>,
    R: Coordinate<Repr = Q::Repr>,
    Q::Output: Coordinate<Repr = Q::Repr>,
{
    type Output = Complex<Q::Output>;

    #[inline]
    fn mul(self, rhs: Complex<R>) -> Self::Output {
        *self * rhs
    }
}

impl<Q, R> Mul<&Complex<R>> for &Complex<Q>
where
    Q: Coordinate + Mul<R>,
    R: Coordinate<Repr = Q::Repr>,
    Q::Output: Coordinate<Repr = Q::Repr>,
{
    type Output = Complex<Q::Output>;

    #[inline]
    fn mul(self, rhs: &Complex<R>) -> Self::Output {
        *self * *rhs
    }
}

impl<Q, R> Div<&Complex<R>> for Complex<Q>
where
    Q: Coordinate + Div<R>,
    R: Coordinate<Repr = Q::Repr>,
    Q::Output: Coordinate<Repr = Q::Repr>,
{
    type Output = Complex<Q::Output>;

    #[inline]
    fn div(self, rhs: &Complex<R>) -> Self::Output {
        self / *rhs
    }
}

impl<Q, R> Div<Complex<R>> for &Complex<Q>
where
    Q: Coordinate + Div<R>,
    R: Coordinate<Repr = Q::Repr>,
    Q::Output: Coordinate<Repr = Q::Repr>,
{
    type Output = Complex<Q::Output>;

    #[inline]
    fn div(self, rhs: Complex<R>) -> Self::Output {
        *self / rhs
    }
}

impl<Q, R> Div<&Complex<R>> for &Complex<Q>
where
    Q: Coordinate + Div<R>,
    R: Coordinate<Repr = Q::Repr>,
    Q::Output: Coordinate<Repr = Q::Repr>,
{
    type Output = Complex<Q::Output>;

    #[inline]
    fn div(self, rhs: &Complex<R>) -> Self::Output {
        *self / *rhs
    }
}

impl<Q: AddAssign<R>, R> AddAssign<Complex<R>> for Complex<Q> {
    #[inline]
    fn add_assign(&mut self, rhs: Complex<R>) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}

impl<Q: AddAssign<R>, R: Copy> AddAssign<&Complex<R>> for Complex<Q> {
    #[inline]
    fn add_assign(&mut self, rhs: &Complex<R>) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}

impl<Q: SubAssign<R>, R> SubAssign<Complex<R>> for Complex<Q> {
    #[inline]
    fn sub_assign(&mut self, rhs: Complex<R>) {
        self.re -= rhs.re;
        self.im -= rhs.im;
    }
}

impl<Q: SubAssign<R>, R: Copy> SubAssign<&Complex<R>> for Complex<Q> {
    #[inline]
    fn sub_assign(&mut self, rhs: &Complex<R>) {
        self.re -= rhs.re;
        self.im -= rhs.im;
    }
}

impl<Q, R> MulAssign<Complex<R>> for Complex<Q>
where
    Q: Coordinate + Mul<R, Output = Q>,
    R: Coordinate<Repr = Q::Repr>,
{
    #[inline]
    fn mul_assign(&mut self, rhs: Complex<R>) {
        *self = *self * rhs;
    }
}

impl<Q, R> MulAssign<&Complex<R>> for Complex<Q>
where
    Q: Coordinate + Mul<R, Output = Q>,
    R: Coordinate<Repr = Q::Repr>,
{
    #[inline]
    fn mul_assign(&mut self, rhs: &Complex<R>) {
        *self = *self * *rhs;
    }
}

impl<Q, R> DivAssign<Complex<R>> for Complex<Q>
where
    Q: Coordinate + Div<R, Output = Q>,
    R: Coordinate<Repr = Q::Repr>,
{
    #[inline]
    fn div_assign(&mut self, rhs: Complex<R>) {
        *self = *self / rhs;
    }
}

impl<Q, R> DivAssign<&Complex<R>> for Complex<Q>
where
    Q: Coordinate + Div<R, Output = Q>,
    R: Coordinate<Repr = Q::Repr>,
{
    #[inline]
    fn div_assign(&mut self, rhs: &Complex<R>) {
        *self = *self / *rhs;
    }
}

impl<Q: MulAssign<R>, R: ComplexFactor> MulAssign<R> for Complex<Q> {
    #[inline]
    fn mul_assign(&mut self, rhs: R) {
        self.re *= rhs;
        self.im *= rhs;
    }
}

impl<Q: DivAssign<R>, R: ComplexFactor> DivAssign<R> for Complex<Q> {
    #[inline]
    fn div_assign(&mut self, rhs: R) {
        self.re /= rhs;
        self.im /= rhs;
    }
}

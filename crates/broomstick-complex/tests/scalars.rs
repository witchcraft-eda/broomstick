//! Integration tests for scalar-trait implementations on `Complex`.

use broomstick_complex::Complex;
use broomstick_core::{Arithmetic, Elementary, Float};

#[test]
fn the_same_algorithm_accepts_real_and_complex_scalars() {
    fn close<T: Arithmetic>(actual: T, expected: T) {
        let tolerance = T::Real::from_f64(8.0) * T::Real::EPSILON;

        assert!(
            (actual - expected).abs() <= tolerance,
            "{actual:?} vs {expected:?}"
        );
    }

    fn arithmetic<T: Arithmetic>(mut x: T, y: T) -> T {
        x *= y;
        x /= y;
        x
    }

    fn evaluate<T: Elementary>(x: T) -> T {
        let (s, c) = x.sinh_cosh();
        close(s, x.sinh());
        close(c, x.cosh());

        let (s, c) = x.sin_cos();
        close(s, x.sin());
        close(c, x.cos());

        assert_eq!(x.powf(T::Real::from_f64(2.0)), x.powi(2));

        close(x.log(T::Real::from_f64(2.0)), x.log2());

        arithmetic(x, T::from_real(T::Real::from_f64(2.0))).tanh()
    }

    fn check<R: Float>() {
        let x = R::from_f64(0.75);
        let z = Complex::new(x, -x);

        // Independent mpmath references for tanh(0.75) and tanh(0.75 - 0.75i).
        close(evaluate(x), R::from_f64(0.6351489523872873));

        close(
            evaluate(z),
            Complex::new(0.8787249044237618, -0.4116527234926979).map(R::from_f64),
        );
    }

    check::<f32>();
    check::<f64>();
}

#[test]
fn mixed_arithmetic_handles_both_operand_orders_and_references() {
    macro_rules! operands {
        ($lhs:ident $op:tt $rhs:ident, $expected:expr) => {{
            assert_eq!($lhs $op $rhs, $expected);
            assert_eq!(&$lhs $op $rhs, $expected);
            assert_eq!($lhs $op &$rhs, $expected);
            assert_eq!(&$lhs $op &$rhs, $expected);
        }};
    }

    macro_rules! check {
        ($ty:ty) => {{
            type C = Complex<$ty>;

            let z = C::new(1.0, -1.0);
            let x: $ty = 2.0;

            operands!(x + z, C::new(3.0, -1.0));
            operands!(x - z, C::new(1.0, 1.0));
            operands!(x * z, C::new(2.0, -2.0));
            operands!(x / z, C::new(1.0, 1.0));

            operands!(z + x, C::new(3.0, -1.0));
            operands!(z - x, C::new(-1.0, -1.0));
            operands!(z * x, C::new(2.0, -2.0));
            operands!(z / x, C::new(0.5, -0.5));

            let mut a = z;
            a += &x;
            a -= &x;
            a *= &x;
            a /= &x;
            assert_eq!(a, z);
        }};
    }

    check!(f32);
    check!(f64);
}

#[test]
fn formatting_the_most_negative_imaginary_part_does_not_negate_it() {
    #[derive(Clone, Copy, PartialEq, PartialOrd)]
    struct AltInt(i32);

    impl core::ops::Add for AltInt {
        type Output = Self;

        fn add(self, rhs: Self) -> Self {
            Self(self.0 + rhs.0)
        }
    }

    impl broomstick_core::Zero for AltInt {
        const ZERO: Self = Self(0);

        fn is_zero(&self) -> bool {
            self.0 == 0
        }
    }

    impl core::fmt::Display for AltInt {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            if f.alternate() {
                write!(f, "{}u", self.0)
            } else {
                self.0.fmt(f)
            }
        }
    }

    let z = Complex::new(1, i32::MIN);

    assert_eq!(format!("{z}"), "1 - 2147483648i");
    assert_eq!(format!("{z:.2e}"), "1.00e0 - 2.15e9i");
    assert_eq!(format!("{z:.2E}"), "1.00E0 - 2.15E9i");
    assert_eq!(format!("{:+}", Complex::new(1.0, -2.0)), "+1 - 2i");
    assert_eq!(format!("{:>12}", Complex::new(1.0, -2.0)), "      1 - 2i");
    assert_eq!(format!("{:<12}", Complex::new(1.0, 2.0)), "1 + 2i      ");
    assert_eq!(
        format!("{:>+14.1}", Complex::new(1.0, -2.0)),
        "   +1.0 - 2.0i"
    );
    assert_eq!(
        format!("{:*^14.1}", Complex::new(1.0, -2.0)),
        "**1.0 - 2.0i**"
    );

    let alt = Complex::new(AltInt(3), AltInt(-4));

    assert_eq!(format!("{alt:#}"), "3u - 4ui");
    assert_eq!(format!("{alt:>#12}"), "    3u - 4ui");
}

#[test]
fn phasors_conversions_formatting_and_iterator_products() {
    type C = Complex<f64>;

    let z = C::from((2.0, -0.25));

    assert_eq!(<[f64; 2]>::from(z), [2.0, -0.25]);
    assert_eq!(<(f64, f64)>::from(C::from([2.0, -0.25])), (2.0, -0.25));

    assert_eq!(format!("{z:.2e}"), "2.00e0 - 2.50e-1i");
    assert_eq!(format!("{z:E}"), "2E0 - 2.5E-1i");
    assert_eq!(format!("{:e}", C::new(1.0, -0.0)), "1e0 + 0e0i");

    assert_eq!(C::cis(0.0), C::ONE);
    assert_eq!(
        C::cis(0.75),
        C::new(
            broomstick_complex::Elementary::cos(0.75),
            broomstick_complex::Elementary::sin(0.75)
        )
    );

    let values = [C::I, z, C::I];

    assert_eq!(values.iter().product::<C>(), -z);
    assert_eq!(values.into_iter().product::<C>(), -z);
    assert_eq!(core::iter::empty::<C>().product::<C>(), C::ONE);

    let infinite = C::from(f64::INFINITY);

    assert_eq!([infinite].into_iter().product::<C>(), infinite);
}

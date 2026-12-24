//! Independent 100-decimal-digit references from tests/data/generate.py.

use broomstick_complex::Complex;
use broomstick_core::Float;

fn evaluate<T: Float>(name: &str, z: Complex<T>) -> Complex<T> {
    match name {
        "sin" => z.sin(),
        "cos" => z.cos(),
        "tan" => z.tan(),
        "asin" => z.asin(),
        "acos" => z.acos(),
        "atan" => z.atan(),

        "sinh" => z.sinh(),
        "cosh" => z.cosh(),
        "tanh" => z.tanh(),
        "asinh" => z.asinh(),
        "acosh" => z.acosh(),
        "atanh" => z.atanh(),

        "exp" => z.exp(),
        "exp2" => z.exp2(),
        "exp_m1" => z.exp_m1(),

        "ln" => z.ln(),
        "ln_1p" => z.ln_1p(),
        "log2" => z.log2(),
        "log10" => z.log10(),

        "sqrt" => z.sqrt(),
        "cbrt" => z.cbrt(),
        "recip" => z.recip(),

        "powi" => z.powi(-3),
        "powf" => z.powf(T::from_f64(1.25)),
        "powc" => z.powc(Complex::new(T::from_f64(-0.75), T::from_f64(0.5))),

        _ => panic!("unknown function {name}"),
    }
}

// Compare the two components independently. A large real part must never
// mask a missing imaginary part near a branch cut, or vice versa.
macro_rules! reference_test {
    ($name:ident, $ty:ty) => {
        #[test]
        fn $name() {
            let check = |row: &str, actual: Complex<$ty>, expected: [$ty; 2], limit| {
                for (a, b) in actual.into_parts().into_iter().zip(expected) {
                    let distance = a.to_bits().abs_diff(b.to_bits());
                    assert!(
                        a == b || distance <= limit,
                        "{row} returned {actual:?}, expected {expected:?} ({distance} ULPs)"
                    );
                }
            };

            for row in include_str!("data/elementary.txt").lines() {
                let mut fields = row.split_ascii_whitespace();
                let name = fields.next().unwrap();
                let mut number = || fields.next().unwrap().parse::<$ty>().unwrap();

                let z = Complex::new(number(), number());
                let expected = [number(), number()];
                assert!(fields.next().is_none());

                check(row, evaluate(name, z), expected, 16);
            }

            for row in include_str!("data/powi.txt").lines() {
                let mut fields = row.split_ascii_whitespace();
                let x = fields.next().unwrap().parse::<$ty>().unwrap();
                let y = fields.next().unwrap().parse::<$ty>().unwrap();
                let exponent = fields.next().unwrap();
                let expected = core::array::from_fn(|_| fields.next().unwrap().parse().unwrap());
                assert!(fields.next().is_none());

                let z = Complex::new(x, y);
                match exponent.parse::<i32>() {
                    Ok(n) => check(row, z.powi(n), expected, 2),
                    Err(_) => check(row, z.powf(exponent.parse().unwrap()), expected, 16),
                }
            }
        }
    };
}

reference_test!(single_precision, f32);
reference_test!(double_precision, f64);

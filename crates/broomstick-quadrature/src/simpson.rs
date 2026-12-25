//! Non-uniform composite Simpson integration for sampled data.

use broomstick_core::Scaled;
use broomstick_sum::{LengthMismatch, ScaledSum};

use crate::{Error, finite};

/// Integrate sampled data `(x, y)` using non-uniform composite Simpson's rule.
///
/// Over each consecutive pair of intervals `[x_i, x_{i+1}, x_{i+2}]` with widths
/// `h0 = x_{i+1} - x_i` and `h1 = x_{i+2} - x_{i+1}`, integrates the exact
/// 3-point Lagrange quadratic interpolant:
///
/// `((h0 + h1) / 6) * [(2 - h1/h0) * y_i + ((h0 + h1)^2 / (h0 * h1)) * y_{i+1} + (2 - h0/h1) * y_{i+2}]`.
///
/// For an even number of points `n >= 4` (an odd number of intervals), the
/// trailing interval `[x_{n-2}, x_{n-1}]` is integrated using the exact 3-point
/// quadratic through the final three points `(x_{n-3}, x_{n-2}, x_{n-1})`, so
/// all quadratic polynomials `a*x^2 + b*x + c` are integrated to machine
/// precision for every `n >= 3` on arbitrary non-uniform grids.
///
/// Empty and single-sample inputs return `0.0`; two-point inputs use the
/// trapezoid rule. Accumulation uses [`ScaledSum`] in extended range.
///
/// # Errors
///
/// Rejects mismatched slice lengths, nonfinite coordinates or samples,
/// non-increasing `x` coordinates, and integrals overflowing `f64`.
pub fn simpson(x: &[f64], y: &[f64]) -> Result<f64, Error> {
    LengthMismatch::check(x.len(), y.len())?;

    if x.iter().any(|v| !v.is_finite()) || y.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }

    let n = x.len();

    if n < 2 {
        return Ok(0.0);
    }

    for w in x.windows(2) {
        if w[1] <= w[0] {
            return Err(Error::InvalidDomain);
        }
    }

    let mut sum = ScaledSum::new();

    if n == 2 {
        let width = Scaled::from(x[1]) - Scaled::from(x[0]);
        let half = width.shifted(-1);
        sum.add_product(half, Scaled::new(y[0]));
        sum.add_product(half, Scaled::new(y[1]));

        return finite(sum.total().rounded());
    }

    let two = Scaled::from(2.0);
    let three = Scaled::from(3.0);
    let six = Scaled::from(6.0);

    // Pair consecutive intervals: [0, 1, 2], [2, 3, 4], ...
    let mut i = 0usize;

    while i + 2 < n {
        let h0 = Scaled::from(x[i + 1]) - Scaled::from(x[i]);
        let h1 = Scaled::from(x[i + 2]) - Scaled::from(x[i + 1]);
        let h_sum = h0 + h1;
        let factor = h_sum / six;

        let w0 = factor * (two - h1 / h0);
        let w1 = factor * ((h_sum * h_sum) / (h0 * h1));
        let w2 = factor * (two - h0 / h1);

        sum.add_product(w0, Scaled::new(y[i]));
        sum.add_product(w1, Scaled::new(y[i + 1]));
        sum.add_product(w2, Scaled::new(y[i + 2]));

        i += 2;
    }

    // Trailing single interval when n is even (n >= 4): integrate the exact
    // 3-point Lagrange quadratic through (x[n-3], x[n-2], x[n-1]) over [x[n-2], x[n-1]].
    if i + 1 == n - 1 {
        let h0 = Scaled::from(x[n - 2]) - Scaled::from(x[n - 3]);
        let h1 = Scaled::from(x[n - 1]) - Scaled::from(x[n - 2]);
        let h_sum = h0 + h1;
        let h1_sq = h1 * h1;
        let three_h0_h1 = three * h0 * h1;

        let alpha = (two * h1_sq + three_h0_h1) / (six * h_sum);
        let beta = (h1_sq + three_h0_h1) / (six * h0);
        let gamma = (h1_sq * h1) / (six * h0 * h_sum);

        sum.add_product(-gamma, Scaled::new(y[n - 3]));
        sum.add_product(beta, Scaled::new(y[n - 2]));
        sum.add_product(alpha, Scaled::new(y[n - 1]));
    }

    finite(sum.total().rounded())
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;

    #[test]
    fn nonuniform_simpson_is_exact_on_all_quadratics_for_odd_and_even_point_counts() {
        let quad = |x: f64| 2.5 * x * x - 1.75 * x + 3.25;
        let antideriv = |x: f64| (2.5 / 3.0) * x.powi(3) - 0.875 * x * x + 3.25 * x;

        let grids: [&[f64]; 4] = [
            &[-1.0, 0.2, 2.5],                            // n = 3 (odd)
            &[-1.0, -0.3, 0.8, 3.1],                      // n = 4 (even)
            &[0.0, 0.1, 0.45, 1.2, 2.8],                  // n = 5 (odd)
            &[-2.0, -1.7, -0.5, 0.0, 0.3, 1.9, 4.2, 5.0], // n = 8 (even)
        ];

        for xs in grids {
            let ys: Vec<f64> = xs.iter().map(|&x| quad(x)).collect();
            let exact = antideriv(*xs.last().unwrap()) - antideriv(xs[0]);
            let got = simpson(xs, &ys).unwrap();

            assert!(
                (got - exact).abs() <= 1e-12 * (1.0 + exact.abs()),
                "n={}: got {got}, expected {exact}",
                xs.len()
            );
        }

        // Edge cases: empty, 1 point, 2 points, extreme scale, invalid domain/non-finite.
        assert_eq!(simpson(&[], &[]), Ok(0.0));
        assert_eq!(simpson(&[1.0], &[5.0]), Ok(0.0));
        assert_eq!(simpson(&[0.0, 2.0], &[1.0, 5.0]), Ok(6.0));

        // Extreme grid scaling (h0 * h1 would overflow raw f64)
        let big_x = [0.0, 1e200, 3e200];
        let big_y = [2.0, 2.0, 2.0];

        assert!((simpson(&big_x, &big_y).unwrap() / 6e200 - 1.0).abs() <= 2.0 * f64::EPSILON);

        assert_eq!(
            simpson(&[1.0, 1.0, 2.0], &[0.0; 3]),
            Err(Error::InvalidDomain)
        );
        assert_eq!(
            simpson(&[0.0, 1.0], &[f64::NAN, 1.0]),
            Err(Error::NonFinite)
        );
    }
}

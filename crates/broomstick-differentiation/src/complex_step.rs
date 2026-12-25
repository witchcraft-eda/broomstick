//! Complex-step differentiation: $f'(x) \approx \operatorname{Im}(f(x + i h)) / h$.
//!
//! For real-valued analytic functions evaluated in complex arithmetic, taking
//! a tiny imaginary step `h` avoids subtractive cancellation completely and
//! yields machine-precision first derivatives (~1e-16 for `f64`).

use broomstick_complex::Complex;
use broomstick_core::{Float, Scaled};

use crate::{Error, checked};

/// Choose a default complex step size small enough that $O(h^2)$ truncation
/// lies far below machine epsilon while staying well inside the normal range.
#[inline]
fn default_complex_step<F: Float>(x: F) -> F {
    let base = if F::EPSILON.to_f64() < 1.0e-10 {
        F::from_f64(1.0e-30)
    } else {
        F::from_f64(1.0e-12)
    };
    let scale = x.abs().max(F::ONE);

    if scale.is_finite() {
        base * scale
    } else {
        base
    }
}

/// First derivative via the complex-step formula `Im(f(x + i*h)) / h` using
/// a precision-appropriate default step (`1e-30` scaled for `f64`, `1e-12` for `f32`).
///
/// Requires `f` to be real-analytic at `x` (real inputs produce real outputs
/// and no non-analytic operations such as `abs`, `conj`, or `re`/`im` are taken
/// inside `f`).
///
/// # Errors
///
/// Rejects non-finite coordinates, steps, or outputs.
pub fn complex_step<F: Float>(
    mut f: impl FnMut(Complex<F>) -> Complex<F>,
    x: F,
) -> Result<F, Error> {
    try_complex_step(|z| Ok(f(z)), x)
}

/// Fallible variant of [`complex_step`] with default imaginary step.
///
/// # Errors
///
/// Propagates [`Error::Evaluation`] and rejects non-finite coordinates or results.
pub fn try_complex_step<F: Float, E>(
    f: impl FnMut(Complex<F>) -> Result<Complex<F>, E>,
    x: F,
) -> Result<F, Error<E>> {
    if !x.is_finite() {
        return Err(Error::Range);
    }

    let h = default_complex_step(x);

    try_complex_step_with(f, x, h)
}

/// First derivative via the complex-step formula `Im(f(x + i*h)) / h` with an
/// explicit positive imaginary step `h`.
///
/// # Errors
///
/// Rejects non-finite or non-positive `h`, non-finite `x`, and non-finite results.
pub fn complex_step_with<F: Float>(
    mut f: impl FnMut(Complex<F>) -> Complex<F>,
    x: F,
    h: F,
) -> Result<F, Error> {
    try_complex_step_with(|z| Ok(f(z)), x, h)
}

/// Fallible variant of [`complex_step_with`] with an explicit positive step `h`.
///
/// # Errors
///
/// Propagates [`Error::Evaluation`] and rejects invalid steps or non-finite values.
pub fn try_complex_step_with<F: Float, E>(
    mut f: impl FnMut(Complex<F>) -> Result<Complex<F>, E>,
    x: F,
    h: F,
) -> Result<F, Error<E>> {
    if !h.is_finite() || h <= F::ZERO {
        return Err(Error::Step);
    }

    if !x.is_finite() {
        return Err(Error::Range);
    }

    let val = f(Complex::new(x, h)).map_err(Error::Evaluation)?;

    if !val.re.is_finite() || !val.im.is_finite() {
        return Err(Error::Range);
    }

    checked(Scaled::new(val.im) / Scaled::new(h))
}

#[cfg(test)]
mod tests {
    use broomstick_core::Elementary;

    use super::*;

    #[test]
    fn complex_step_achieves_machine_precision_without_cancellation() {
        // Classic Martins et al. benchmark: f(x) = exp(x) / (sin(x)^3 + cos(x)^3) at x = 1.5.
        fn bench<T: Elementary + Copy>(x: T) -> T {
            let s = x.sin();
            let c = x.cos();
            x.exp() / (s * s * s + c * c * c)
        }

        let x = 1.5_f64;
        let (_, exact) = crate::derivative(bench::<crate::Dual<f64>>, x);
        let cs = complex_step(bench::<Complex<f64>>, x).unwrap();

        assert!(
            (cs - exact).abs() <= 4.0 * f64::EPSILON * exact.abs(),
            "cs={cs}, exact={exact}"
        );

        // Works in f32 as well.
        let x32 = 1.5_f32;
        let (_, exact32) = crate::derivative(bench::<crate::Dual<f32>>, x32);
        let cs32 = complex_step(bench::<Complex<f32>>, x32).unwrap();

        assert!(
            (cs32 - exact32).abs() <= 4.0 * f32::EPSILON * exact32.abs(),
            "cs32={cs32}, exact32={exact32}"
        );

        // Error handling.
        assert_eq!(
            complex_step_with(|z: Complex<f64>| z, 1.0, 0.0),
            Err(Error::Step)
        );
        assert_eq!(
            complex_step_with(|z: Complex<f64>| z, f64::NAN, 1e-30),
            Err(Error::Range)
        );
        assert_eq!(
            try_complex_step(|_: Complex<f64>| Err("bad"), 1.0),
            Err(Error::Evaluation("bad"))
        );
    }
}

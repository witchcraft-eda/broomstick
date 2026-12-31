#![cfg_attr(not(feature = "std"), no_std)]
#![doc = include_str!("../README.md")]
#![deny(missing_docs)]
#![forbid(unsafe_code)]

extern crate alloc;

#[cfg(all(test, not(feature = "std")))]
extern crate std;

mod adaptive;
mod cubature;
mod fixed;
mod gauss_kronrod;
mod gaussian;
mod improper;
mod oscillatory;
mod power;
mod simpson;
mod smolyak;
mod tanh_sinh;

use alloc::vec::Vec;

use broomstick_core::Scaled;
use broomstick_interpolation::{Curve, Samples};
use broomstick_sum::ScaledSum;

pub use adaptive::{AdaptiveOptions, AdaptiveReport, BreakpointOptions, CallbackError};
pub use broomstick_stats::{DistributionSpec, WienerAskeyFamily};
pub use broomstick_sum::LengthMismatch;
pub use cubature::{
    CubatureOptions, CubatureReport, QmcOptions, QmcReport, SMOLYAK_MAX_DIM, SparseGridReport,
    genz_malik, genz_malik_with, qmc_integrate, qmc_integrate_with, smolyak_clenshaw_curtis,
    try_genz_malik_with, try_qmc_integrate_with, try_smolyak_clenshaw_curtis,
};
pub use fixed::{
    clenshaw_curtis, gauss_legendre_7, gauss_legendre_15, gauss_legendre_31, try_clenshaw_curtis,
    try_gauss_legendre_7, try_gauss_legendre_15, try_gauss_legendre_31,
};
pub use gauss_kronrod::{
    gauss_kronrod, gauss_kronrod_breakpoints, gauss_kronrod_with, try_gauss_kronrod,
    try_gauss_kronrod_breakpoints, try_gauss_kronrod_with,
};
pub use gaussian::{
    GaussianRule, gauss_hermite_probabilist_rule, gauss_hermite_rule, gauss_jacobi_rule,
    gauss_laguerre_rule, gauss_legendre_rule, golub_welsch,
};
pub use improper::{
    integrate_infinite, integrate_infinite_with, integrate_semi_infinite_lower,
    integrate_semi_infinite_lower_with, integrate_semi_infinite_upper,
    integrate_semi_infinite_upper_with, try_integrate_infinite, try_integrate_infinite_with,
    try_integrate_semi_infinite_lower, try_integrate_semi_infinite_lower_with,
    try_integrate_semi_infinite_upper, try_integrate_semi_infinite_upper_with,
};
pub use oscillatory::{
    filon_clenshaw_curtis, filon_clenshaw_curtis_cos, filon_clenshaw_curtis_sin, levin_collocation,
    levin_collocation_complex,
};
pub use power::{integrated_rms, power_law, power_law_segment, squared_power_law_segment};
pub use simpson::simpson;
pub use smolyak::{
    GAUSS_PATTERSON_MAX_LEVEL, SMOLYAK_GRID_MAX_DIM, SMOLYAK_GRID_MAX_LEVEL, SmolyakGrid,
    SmolyakRule1d, clenshaw_curtis_rule, gauss_patterson_rule,
};
pub use tanh_sinh::{tanh_sinh, tanh_sinh_with, try_tanh_sinh, try_tanh_sinh_with};

/// A sample or computed area could not be integrated.
#[derive(Debug, Copy, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// The coordinates and samples differ in length.
    #[error("quadrature sample count mismatch ({0})")]
    LengthMismatch(#[from] LengthMismatch),
    /// A coordinate or sample was infinite or NaN.
    #[error("non-finite coordinate or sample")]
    NonFinite,
    /// The samples do not meet the power-law domain requirements.
    #[error("expected strictly increasing nonnegative x and nonnegative y")]
    InvalidDomain,
    /// The result is outside the finite binary64 range.
    #[error("integral outside the floating-point range")]
    Overflow,
}

fn finite(x: f64) -> Result<f64, Error> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(Error::Overflow)
    }
}

/// Integrate adjacent samples in input order. Descending intervals contribute
/// negative areas. Empty and single-sample traces have integral zero.
///
/// # Errors
///
/// Rejects mismatched lengths, nonfinite inputs and a total outside the finite `f64` range.
#[doc(alias = "trapz")]
pub fn trapezoid(x: &[f64], y: &[f64]) -> Result<f64, Error> {
    trapezoid_iter(x, y.iter().copied())
}

/// Streaming ordinates allow a caller to convert samples while integrating.
///
/// # Errors
///
/// Rejects mismatched lengths, nonfinite inputs and a total outside the finite `f64` range.
pub fn trapezoid_iter(x: &[f64], y: impl ExactSizeIterator<Item = f64>) -> Result<f64, Error> {
    accumulate(x, y, |_, _| {})
}

/// Integral from the first abscissa to each sample, including the initial zero.
///
/// # Errors
///
/// Rejects mismatched lengths, nonfinite inputs and overflow of any partial integral.
#[doc(alias = "cumtrapz")]
pub fn cumulative_trapezoid(x: &[f64], y: &[f64]) -> Result<Vec<f64>, Error> {
    let mut out = Vec::with_capacity(x.len());
    accumulate(x, y.iter().copied(), |_, v| out.push(v))?;

    if out.iter().all(|v| v.is_finite()) {
        Ok(out)
    } else {
        Err(Error::Overflow)
    }
}

// Adding the heights first can round away a term that survives cancellation
// between adjacent trapezoids. Keep both products in the compensated sum.
fn add_trapezoid(sum: &mut ScaledSum<f64>, width: Scaled<f64>, a: f64, b: f64) {
    let half_width = width.shifted(-1);

    sum.add_product(half_width, Scaled::new(a));
    sum.add_product(half_width, Scaled::new(b));
}

fn accumulate(
    x: &[f64],
    y: impl ExactSizeIterator<Item = f64>,
    mut emit: impl FnMut(usize, f64),
) -> Result<f64, Error> {
    LengthMismatch::check(x.len(), y.len())?;

    let mut sum = ScaledSum::new();
    let mut previous = 0.;

    // A user-defined ExactSizeIterator can misreport its length.
    let mut count = 0;
    for (i, v) in y.enumerate() {
        let Some(&coordinate) = x.get(i) else {
            return Err(LengthMismatch {
                expected: x.len(),
                actual: i + 1,
            }
            .into());
        };

        if !v.is_finite() || !coordinate.is_finite() {
            return Err(Error::NonFinite);
        }

        if i > 0 {
            let width = Scaled::from(coordinate) - Scaled::from(x[i - 1]);
            add_trapezoid(&mut sum, width, previous, v);
        }

        emit(i, sum.total().rounded());
        previous = v;
        count += 1;
    }

    LengthMismatch::check(x.len(), count)?;
    finite(sum.total().rounded())
}

/// Integrate a piecewise linear or Hermite curve over its original knots.
///
/// # Errors
///
/// Returns [`Error::Overflow`] when the integrated area is outside the finite `f64` range.
pub fn integrate_curve(curve: &Curve<impl Samples<1>>) -> Result<f64, Error> {
    let mut sum = ScaledSum::new();

    for segment in curve.segments() {
        let width = Scaled::new(segment.width);
        let [a, b] = segment.values;

        add_trapezoid(&mut sum, width, a, b);

        if let Some([m, k]) = segment.slopes {
            // Integral of the two Hermite tangent bases is ±h²/12.
            let delta = Scaled::from(m) - Scaled::from(k);
            sum.add_product(width * width, delta / Scaled::from(12.));
        }
    }

    finite(sum.total().rounded())
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use broomstick_interpolation::{Axis, Boundary, Interpolation};

    #[test]
    fn quadrature() {
        assert_eq!(trapezoid(&[-f64::MAX, f64::MAX], &[0.5; 2]), Ok(f64::MAX));
        assert_eq!(
            cumulative_trapezoid(&[0., 2., 1.], &[0., 2., 1.]).unwrap(),
            [0., 2., 0.5]
        );
        assert_eq!(
            trapezoid(&[0.], &[]),
            Err(Error::LengthMismatch(LengthMismatch {
                expected: 1,
                actual: 0
            }))
        );

        let c = Curve::new(
            Axis::new(vec![0., 1., 2.], Boundary::Reject),
            vec![0., 1., 4.],
            Interpolation::MonotoneCubic,
        )
        .unwrap();

        assert!((integrate_curve(&c).unwrap() - 8. / 3.).abs() < 1e-14);
    }

    #[test]
    fn streaming_mismatches_return_the_observed_count() {
        // Simulate an external iterator that incorrectly promises two values.
        struct Samples(core::ops::Range<usize>);

        impl Iterator for Samples {
            type Item = f64;

            fn next(&mut self) -> Option<f64> {
                self.0.next().map(|n| n as f64)
            }

            fn size_hint(&self) -> (usize, Option<usize>) {
                (2, Some(2))
            }
        }

        impl ExactSizeIterator for Samples {}

        for actual in [1, 3] {
            let error = trapezoid_iter(&[0., 1.], Samples(0..actual)).unwrap_err();
            assert_eq!(
                error,
                Error::LengthMismatch(LengthMismatch {
                    expected: 2,
                    actual
                })
            );
        }
    }

    #[test]
    fn amplitude_squared_need_not_fit() {
        for v in [1.0e280, 1.0e-280] {
            let rms = integrated_rms(&[1., 2.], &[v, v]).unwrap();
            assert!((rms / v - 1.).abs() <= 2. * f64::EPSILON);
        }

        assert_eq!(power_law(&[1., 1.], &[1., 2.]), Err(Error::InvalidDomain));
        assert_eq!(integrated_rms(&[1.], &[f64::NAN]), Err(Error::NonFinite));
    }

    #[test]
    fn logarithmic_limit() {
        assert!((power_law(&[1., 4.], &[1., 0.25]).unwrap() - 4f64.ln()).abs() < 1e-14);
        assert!((integrated_rms(&[1., 4.], &[1., 0.5]).unwrap().powi(2) - 4f64.ln()).abs() < 1e-14);
        assert!((integrated_rms(&[1., 2.], &[1e200; 2]).unwrap() / 1e200 - 1.).abs() < 1e-14);
        assert_eq!(power_law(&[0., 1.], &[0., 2.]), Ok(1.));
    }
}

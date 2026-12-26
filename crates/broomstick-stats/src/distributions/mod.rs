//! Continuous probability distributions in `#![no_std]`.

use core::f64::consts::{LN_2, PI};

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Elementary as _;
use broomstick_core::compensated::DoubleDouble;

use crate::StatsError;

mod gamma_family;
mod lifetime;
mod normal_family;

pub use gamma_family::{Beta, ChiSquared, FDist, Gamma};
pub use lifetime::{Exponential, Uniform, Weibull};
pub use normal_family::{Cauchy, Laplace, LogNormal, Normal, StudentT};

pub(super) const HALF_LN_2PI: f64 = 0.918_938_533_204_672_8;
pub(super) const DD_LN_2: DoubleDouble = DoubleDouble::new(LN_2, 2.319_046_813_846_299_6e-17);
pub(super) const DD_PI: DoubleDouble = DoubleDouble::new(PI, 1.224_646_799_147_353_2e-16);
const DD_HALF_LN_2PI: DoubleDouble =
    DoubleDouble::new(0.918_938_533_204_672_8, -6.051_317_705_171_082e-17);

/// 105-bit `DoubleDouble` log-gamma $\ln \Gamma(x)$ for $x > 0$ using argument
/// shift to $y \ge 16$ followed by the 10-term Stirling asymptotic series.
pub(crate) fn lgamma_dd(x: f64) -> DoubleDouble {
    // Stirling coefficients c_k = B_{2k} / (2k * (2k - 1)) as exact (num, den) pairs.
    const STIRLING: [(f64, f64); 10] = [
        (1.0, 12.0),
        (-1.0, 360.0),
        (1.0, 1260.0),
        (-1.0, 1680.0),
        (1.0, 1188.0),
        (-691.0, 360_360.0),
        (1.0, 156.0),
        (-3617.0, 122_400.0),
        (43_867.0, 244_188.0),
        (-174_611.0, 125_400.0),
    ];

    let mut y = DoubleDouble::from(x);
    let mut prod = DoubleDouble::from(1.0);

    while y.rounded() < 16.0 {
        prod *= y;
        y += DoubleDouble::from(1.0);
    }

    let inv_y = DoubleDouble::from(1.0) / y;
    let inv_y2 = inv_y * inv_y;
    let mut poly = DoubleDouble::from(0.0);

    for &(num, den) in STIRLING.iter().rev() {
        let c = DoubleDouble::from(num) / DoubleDouble::from(den);
        poly = poly * inv_y2 + c;
    }

    let asymp = (y - DoubleDouble::from(0.5)) * y.ln() - y + DD_HALF_LN_2PI + poly * inv_y;

    asymp - prod.ln()
}

/// Common interface for continuous univariate probability distributions over `f64`.
pub trait ContinuousDistribution {
    /// Probability density function $f(x)$.
    fn pdf(&self, x: f64) -> f64;

    /// Natural logarithm of the probability density function $\ln f(x)$.
    fn ln_pdf(&self, x: f64) -> f64;

    /// Cumulative distribution function $F(x) = P(X \le x)$.
    fn cdf(&self, x: f64) -> f64;

    /// Survival (complementary CDF) function $S(x) = 1 - F(x) = P(X > x)$,
    /// evaluated without subtractive cancellation in the upper tail.
    fn sf(&self, x: f64) -> f64;

    /// Quantile (inverse CDF) function $F^{-1}(p)$ for $p \in [0, 1]$.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidProbability`] if `p` is `NaN` or outside `[0, 1]`.
    fn quantile(&self, p: f64) -> Result<f64, StatsError>;

    /// Distribution mean (`E[X]`), or `None` if undefined/infinite.
    fn mean(&self) -> Option<f64>;

    /// Distribution variance $\operatorname{Var}(X)$, or `None` if undefined/infinite.
    fn variance(&self) -> Option<f64>;

    /// Distribution standard deviation $\sqrt{\operatorname{Var}(X)}$, or `None` if undefined/infinite.
    #[inline]
    fn std_dev(&self) -> Option<f64> {
        self.variance().map(f64::sqrt)
    }

    /// Distribution skewness, or `None` if undefined/infinite.
    fn skewness(&self) -> Option<f64>;

    /// Distribution excess kurtosis ($\gamma_2 = \kappa - 3$), or `None` if undefined/infinite.
    fn excess_kurtosis(&self) -> Option<f64>;
}

#[inline]
pub(super) fn check_prob(p: f64) -> Result<f64, StatsError> {
    if p.is_nan() || !(0.0..=1.0).contains(&p) {
        Err(StatsError::InvalidProbability)
    } else {
        Ok(p)
    }
}

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Elementary as _;
use broomstick_core::compensated::DoubleDouble;
use broomstick_core::special::tgamma;

use crate::StatsError;

use super::{ContinuousDistribution, check_prob};

/// Continuous uniform distribution $\mathcal{U}(a, b)$ on $[a, b]$ with $a < b$.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Uniform {
    min: f64,
    max: f64,
}

impl Uniform {
    /// Construct $\mathcal{U}(a, b)$ with finite `min < max`.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if bounds are non-finite or `min >= max`.
    pub fn new(min: f64, max: f64) -> Result<Self, StatsError> {
        if !min.is_finite() || !max.is_finite() || min >= max {
            return Err(StatsError::InvalidParameter);
        }

        Ok(Self { min, max })
    }

    /// Standard unit uniform distribution $\mathcal{U}(0, 1)$.
    #[inline]
    #[must_use]
    pub const fn unit() -> Self {
        Self { min: 0.0, max: 1.0 }
    }

    /// Lower bound $a$.
    #[inline]
    #[must_use]
    pub const fn min(&self) -> f64 {
        self.min
    }

    /// Upper bound $b$.
    #[inline]
    #[must_use]
    pub const fn max(&self) -> f64 {
        self.max
    }
}

impl ContinuousDistribution for Uniform {
    fn pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x < self.min || x > self.max {
            0.0
        } else {
            1.0 / (self.max - self.min)
        }
    }

    fn ln_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x < self.min || x > self.max {
            f64::NEG_INFINITY
        } else {
            -(self.max - self.min).ln()
        }
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x <= self.min {
            0.0
        } else if x >= self.max {
            1.0
        } else {
            (x - self.min) / (self.max - self.min)
        }
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x <= self.min {
            1.0
        } else if x >= self.max {
            0.0
        } else {
            (self.max - x) / (self.max - self.min)
        }
    }

    fn quantile(&self, p: f64) -> Result<f64, StatsError> {
        let p = check_prob(p)?;

        Ok(self.min + p * (self.max - self.min))
    }

    fn mean(&self) -> Option<f64> {
        Some(self.min.midpoint(self.max))
    }

    fn variance(&self) -> Option<f64> {
        let w = self.max - self.min;

        Some((w * w) / 12.0)
    }

    fn skewness(&self) -> Option<f64> {
        Some(0.0)
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        Some(-1.2)
    }
}

/// Exponential distribution $\operatorname{Exp}(\lambda)$ with positive rate parameter $\lambda > 0$.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Exponential {
    rate: f64,
}

impl Exponential {
    /// Construct $\operatorname{Exp}(\lambda)$ with positive finite `rate`.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if `rate <= 0` or non-finite.
    pub fn new(rate: f64) -> Result<Self, StatsError> {
        if !rate.is_finite() || rate <= 0.0 {
            return Err(StatsError::InvalidParameter);
        }

        Ok(Self { rate })
    }

    /// Rate parameter $\lambda$.
    #[inline]
    #[must_use]
    pub const fn rate(&self) -> f64 {
        self.rate
    }
}

impl ContinuousDistribution for Exponential {
    fn pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x < 0.0 {
            return 0.0;
        }

        self.rate * (-self.rate * x).exp()
    }

    fn ln_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x < 0.0 {
            return f64::NEG_INFINITY;
        }

        self.rate.ln() - self.rate * x
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x <= 0.0 {
            return 0.0;
        }

        -(-self.rate * x).exp_m1()
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x <= 0.0 {
            return 1.0;
        }

        (-self.rate * x).exp()
    }

    fn quantile(&self, p: f64) -> Result<f64, StatsError> {
        let p = check_prob(p)?;

        if p == 0.0 {
            return Ok(0.0);
        }

        if p == 1.0 {
            return Ok(f64::INFINITY);
        }

        Ok(-(-p).ln_1p() / self.rate)
    }

    fn mean(&self) -> Option<f64> {
        Some(1.0 / self.rate)
    }

    fn variance(&self) -> Option<f64> {
        Some(1.0 / (self.rate * self.rate))
    }

    fn skewness(&self) -> Option<f64> {
        Some(2.0)
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        Some(6.0)
    }
}

/// Two-parameter Weibull distribution with shape $k > 0$ and scale $\lambda > 0$.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Weibull {
    shape: f64,
    scale: f64,
}

impl Weibull {
    /// Construct a Weibull distribution with positive finite `shape` ($k$) and `scale` ($\lambda$).
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if `shape <= 0`, `scale <= 0`, or either is non-finite.
    pub fn new(shape: f64, scale: f64) -> Result<Self, StatsError> {
        if !shape.is_finite() || !scale.is_finite() || shape <= 0.0 || scale <= 0.0 {
            return Err(StatsError::InvalidParameter);
        }

        Ok(Self { shape, scale })
    }

    /// Shape parameter $k$.
    #[inline]
    #[must_use]
    pub const fn shape(&self) -> f64 {
        self.shape
    }

    /// Scale parameter $\lambda$.
    #[inline]
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }
}

impl ContinuousDistribution for Weibull {
    fn pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x < 0.0 {
            return 0.0;
        }

        if x == 0.0 {
            return if self.shape < 1.0 {
                f64::INFINITY
            } else if self.shape == 1.0 {
                1.0 / self.scale
            } else {
                0.0
            };
        }

        self.ln_pdf(x).exp()
    }

    fn ln_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x < 0.0 {
            return f64::NEG_INFINITY;
        }

        if x == 0.0 {
            return if self.shape < 1.0 {
                f64::INFINITY
            } else if self.shape == 1.0 {
                -self.scale.ln()
            } else {
                f64::NEG_INFINITY
            };
        }

        let u = x / self.scale;

        self.shape.ln() - self.scale.ln() + (self.shape - 1.0) * u.ln() - u.powf(self.shape)
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x <= 0.0 {
            return 0.0;
        }

        let u_pow = (DoubleDouble::from(self.shape)
            * (DoubleDouble::from(x) / DoubleDouble::from(self.scale)).ln())
        .exp();

        (-(-u_pow).exp_m1()).rounded()
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x <= 0.0 {
            return 1.0;
        }

        let u_pow = (DoubleDouble::from(self.shape)
            * (DoubleDouble::from(x) / DoubleDouble::from(self.scale)).ln())
        .exp();

        (-u_pow).exp().rounded()
    }

    fn quantile(&self, p: f64) -> Result<f64, StatsError> {
        let p = check_prob(p)?;

        if p == 0.0 {
            return Ok(0.0);
        }

        if p == 1.0 {
            return Ok(f64::INFINITY);
        }

        Ok(self.scale * (-(-p).ln_1p()).powf(1.0 / self.shape))
    }

    fn mean(&self) -> Option<f64> {
        Some(self.scale * tgamma(1.0 + 1.0 / self.shape))
    }

    fn variance(&self) -> Option<f64> {
        let g1 = tgamma(1.0 + 1.0 / self.shape);
        let g2 = tgamma(1.0 + 2.0 / self.shape);

        Some(self.scale * self.scale * (g2 - g1 * g1))
    }

    fn skewness(&self) -> Option<f64> {
        let g1 = tgamma(1.0 + 1.0 / self.shape);
        let g2 = tgamma(1.0 + 2.0 / self.shape);
        let g3 = tgamma(1.0 + 3.0 / self.shape);
        let var = g2 - g1 * g1;

        if var <= 0.0 || !var.is_finite() {
            return None;
        }

        let sigma = var.sqrt();

        Some((g3 - 3.0 * g1 * var - g1 * g1 * g1) / (sigma * sigma * sigma))
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        let g1 = tgamma(1.0 + 1.0 / self.shape);
        let g2 = tgamma(1.0 + 2.0 / self.shape);
        let g3 = tgamma(1.0 + 3.0 / self.shape);
        let g4 = tgamma(1.0 + 4.0 / self.shape);
        let var = g2 - g1 * g1;

        if var <= 0.0 || !var.is_finite() {
            return None;
        }

        let num = g4 - 4.0 * g1 * g3 + 6.0 * g1 * g1 * g2 - 3.0 * g1 * g1 * g1 * g1;

        Some(num / (var * var) - 3.0)
    }
}

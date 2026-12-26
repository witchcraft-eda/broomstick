use core::f64::consts::{FRAC_1_SQRT_2, PI};

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Elementary as _;
use broomstick_core::compensated::DoubleDouble;
use broomstick_core::special::{betainc, betaincinv, ln_beta, normal_cdf, normal_inv_cdf};

use crate::StatsError;

use super::{ContinuousDistribution, DD_PI, HALF_LN_2PI, check_prob};

const _: f64 = FRAC_1_SQRT_2;

/// Normal (Gaussian) distribution $\mathcal{N}(\mu, \sigma^2)$.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Normal {
    mean: f64,
    std_dev: f64,
}

impl Normal {
    /// Construct $\mathcal{N}(\mu, \sigma^2)$ with finite `mean` and positive finite `std_dev`.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if `mean` is non-finite or `std_dev <= 0` / non-finite.
    pub fn new(mean: f64, std_dev: f64) -> Result<Self, StatsError> {
        if !mean.is_finite() || !std_dev.is_finite() || std_dev <= 0.0 {
            return Err(StatsError::InvalidParameter);
        }

        Ok(Self { mean, std_dev })
    }

    /// Standard normal distribution $\mathcal{N}(0, 1)$.
    #[inline]
    #[must_use]
    pub const fn standard() -> Self {
        Self {
            mean: 0.0,
            std_dev: 1.0,
        }
    }

    /// Mean parameter $\mu$.
    #[inline]
    #[must_use]
    pub const fn mean_param(&self) -> f64 {
        self.mean
    }

    /// Standard deviation parameter $\sigma$.
    #[inline]
    #[must_use]
    pub const fn std_dev_param(&self) -> f64 {
        self.std_dev
    }
}

impl ContinuousDistribution for Normal {
    fn pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        self.ln_pdf(x).exp()
    }

    fn ln_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        let z = (x - self.mean) / self.std_dev;

        -0.5 * z * z - HALF_LN_2PI - self.std_dev.ln()
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        normal_cdf((x - self.mean) / self.std_dev)
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        normal_cdf(-(x - self.mean) / self.std_dev)
    }

    fn quantile(&self, p: f64) -> Result<f64, StatsError> {
        let p = check_prob(p)?;

        if p == 0.0 {
            return Ok(f64::NEG_INFINITY);
        }

        if p == 1.0 {
            return Ok(f64::INFINITY);
        }

        Ok(self.mean + self.std_dev * normal_inv_cdf(p))
    }

    fn mean(&self) -> Option<f64> {
        Some(self.mean)
    }

    fn variance(&self) -> Option<f64> {
        Some(self.std_dev * self.std_dev)
    }

    fn skewness(&self) -> Option<f64> {
        Some(0.0)
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        Some(0.0)
    }
}

/// Student's $t$-distribution with $\nu > 0$ degrees of freedom (with optional location and scale).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StudentT {
    df: f64,
    location: f64,
    scale: f64,
}

impl StudentT {
    /// Standard Student's $t$-distribution with `df > 0` degrees of freedom.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if `df <= 0` or non-finite.
    pub fn new(df: f64) -> Result<Self, StatsError> {
        Self::new_location_scale(df, 0.0, 1.0)
    }

    /// Location-scale Student's $t$-distribution.
    ///
    /// # Errors
    ///
    /// Rejects non-positive/non-finite `df` or `scale`, or non-finite `location`.
    pub fn new_location_scale(df: f64, location: f64, scale: f64) -> Result<Self, StatsError> {
        if !df.is_finite()
            || df <= 0.0
            || !location.is_finite()
            || !scale.is_finite()
            || scale <= 0.0
        {
            return Err(StatsError::InvalidParameter);
        }

        Ok(Self {
            df,
            location,
            scale,
        })
    }

    /// Degrees of freedom $\nu$.
    #[inline]
    #[must_use]
    pub const fn df(&self) -> f64 {
        self.df
    }
}

impl ContinuousDistribution for StudentT {
    fn pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        self.ln_pdf(x).exp()
    }

    fn ln_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        let t = (x - self.location) / self.scale;
        let half_df = 0.5 * self.df;
        let ln_norm = -0.5 * self.df.ln() - ln_beta(half_df, 0.5) - self.scale.ln();

        ln_norm - f64::midpoint(self.df, 1.0) * ((t * t) / self.df).ln_1p()
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x == f64::NEG_INFINITY {
            return 0.0;
        }

        if x == f64::INFINITY {
            return 1.0;
        }

        let t = (x - self.location) / self.scale;

        if t == 0.0 {
            return 0.5;
        }

        let x_beta = self.df / (self.df + t * t);
        let tail = 0.5 * betainc(0.5 * self.df, 0.5, x_beta);

        if t > 0.0 { 1.0 - tail } else { tail }
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x == f64::NEG_INFINITY {
            return 1.0;
        }

        if x == f64::INFINITY {
            return 0.0;
        }

        let t = (x - self.location) / self.scale;

        if t == 0.0 {
            return 0.5;
        }

        let x_beta = self.df / (self.df + t * t);
        let tail = 0.5 * betainc(0.5 * self.df, 0.5, x_beta);

        if t > 0.0 { tail } else { 1.0 - tail }
    }

    fn quantile(&self, p: f64) -> Result<f64, StatsError> {
        let p = check_prob(p)?;

        if p == 0.0 {
            return Ok(f64::NEG_INFINITY);
        }

        if p == 1.0 {
            return Ok(f64::INFINITY);
        }

        if p == 0.5 {
            return Ok(self.location);
        }

        // Special exact closed-form for df = 1 (Cauchy) and df = 2.
        let sign = if p < 0.5 { -1.0 } else { 1.0 };
        let tail_p = if p < 0.5 { p } else { 1.0 - p };

        let t_mag = if self.df == 1.0 {
            // cot(pi * tail_p) avoids cancellation near the pi/2 pole of tan(pi * (0.5 - tail_p)).
            1.0 / (PI * tail_p).tan()
        } else if self.df == 2.0 {
            let q = 2.0 * tail_p;
            let one_minus_q = 1.0 - q;

            one_minus_q / (2.0 * tail_p * (1.0 - tail_p)).sqrt()
        } else {
            let x_beta = betaincinv(0.5 * self.df, 0.5, 2.0 * tail_p);

            (self.df * (1.0 - x_beta) / x_beta).sqrt()
        };

        Ok(self.location + self.scale * sign * t_mag)
    }

    fn mean(&self) -> Option<f64> {
        (self.df > 1.0).then_some(self.location)
    }

    fn variance(&self) -> Option<f64> {
        (self.df > 2.0).then_some(self.scale * self.scale * self.df / (self.df - 2.0))
    }

    fn skewness(&self) -> Option<f64> {
        (self.df > 3.0).then_some(0.0)
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        (self.df > 4.0).then_some(6.0 / (self.df - 4.0))
    }
}

/// Log-normal distribution where $\ln X \sim \mathcal{N}(\mu, \sigma^2)$.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LogNormal {
    mu: f64,
    sigma: f64,
}

impl LogNormal {
    /// Construct a log-normal distribution with log-scale location `mu` and positive scale `sigma`.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if `mu` is non-finite or `sigma <= 0` / non-finite.
    pub fn new(mu: f64, sigma: f64) -> Result<Self, StatsError> {
        if !mu.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
            return Err(StatsError::InvalidParameter);
        }

        Ok(Self { mu, sigma })
    }

    /// Log-scale location $\mu$.
    #[inline]
    #[must_use]
    pub const fn mu(&self) -> f64 {
        self.mu
    }

    /// Log-scale standard deviation $\sigma$.
    #[inline]
    #[must_use]
    pub const fn sigma(&self) -> f64 {
        self.sigma
    }
}

impl ContinuousDistribution for LogNormal {
    fn pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x <= 0.0 {
            return 0.0;
        }

        self.ln_pdf(x).exp()
    }

    fn ln_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x <= 0.0 {
            return f64::NEG_INFINITY;
        }

        let lx = x.ln();
        let z = (lx - self.mu) / self.sigma;

        -0.5 * z * z - lx - self.sigma.ln() - HALF_LN_2PI
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x <= 0.0 {
            return 0.0;
        }

        let z = ((DoubleDouble::from(x).ln() - DoubleDouble::from(self.mu))
            / DoubleDouble::from(self.sigma))
        .rounded();

        normal_cdf(z)
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x <= 0.0 {
            return 1.0;
        }

        let z = ((DoubleDouble::from(x).ln() - DoubleDouble::from(self.mu))
            / DoubleDouble::from(self.sigma))
        .rounded();

        normal_cdf(-z)
    }

    fn quantile(&self, p: f64) -> Result<f64, StatsError> {
        let p = check_prob(p)?;

        if p == 0.0 {
            return Ok(0.0);
        }

        if p == 1.0 {
            return Ok(f64::INFINITY);
        }

        Ok((self.mu + self.sigma * normal_inv_cdf(p)).exp())
    }

    fn mean(&self) -> Option<f64> {
        Some((self.mu + 0.5 * self.sigma * self.sigma).exp())
    }

    fn variance(&self) -> Option<f64> {
        let s2 = self.sigma * self.sigma;

        Some(s2.exp_m1() * (2.0 * self.mu + s2).exp())
    }

    fn skewness(&self) -> Option<f64> {
        let s2 = self.sigma * self.sigma;
        let es2 = s2.exp();

        Some((es2 + 2.0) * s2.exp_m1().sqrt())
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        let s2 = self.sigma * self.sigma;

        Some((4.0 * s2).exp() + 2.0 * (3.0 * s2).exp() + 3.0 * (2.0 * s2).exp() - 6.0)
    }
}

/// Cauchy (Lorentz) distribution $\mathrm{Cauchy}(x_0, \gamma)$ ($\gamma > 0$).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Cauchy {
    location: f64,
    scale: f64,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Cauchy {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct Raw {
            location: f64,
            scale: f64,
        }

        let raw = Raw::deserialize(deserializer)?;
        Self::new(raw.location, raw.scale).map_err(serde::de::Error::custom)
    }
}

impl Cauchy {
    /// Construct $\mathrm{Cauchy}(x_0, \gamma)$ with finite `location` and positive finite `scale`.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if `location` is non-finite or `scale <= 0` / non-finite.
    pub fn new(location: f64, scale: f64) -> Result<Self, StatsError> {
        if !location.is_finite() || !scale.is_finite() || scale <= 0.0 {
            return Err(StatsError::InvalidParameter);
        }

        Ok(Self { location, scale })
    }

    /// Standard Cauchy distribution $\mathrm{Cauchy}(0, 1)$.
    #[inline]
    #[must_use]
    pub const fn standard() -> Self {
        Self {
            location: 0.0,
            scale: 1.0,
        }
    }

    /// Location parameter $x_0$.
    #[inline]
    #[must_use]
    pub const fn location(&self) -> f64 {
        self.location
    }

    /// Scale parameter $\gamma$.
    #[inline]
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }
}

impl ContinuousDistribution for Cauchy {
    fn ln_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x.is_infinite() {
            return f64::NEG_INFINITY;
        }

        let z = (DoubleDouble::from(x) - DoubleDouble::from(self.location))
            / DoubleDouble::from(self.scale);
        let pi_s = DD_PI * DoubleDouble::from(self.scale);

        if z.rounded().abs() > 1e8 {
            (-pi_s.ln()
                - DoubleDouble::from(2.0) * DoubleDouble::from(z.rounded().abs()).ln()
                - (DoubleDouble::from(1.0) / (z * z)).ln_1p())
            .rounded()
        } else {
            (-pi_s.ln() - (z * z).ln_1p()).rounded()
        }
    }

    fn pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x.is_infinite() {
            return 0.0;
        }

        let z = (DoubleDouble::from(x) - DoubleDouble::from(self.location))
            / DoubleDouble::from(self.scale);
        (DoubleDouble::from(1.0)
            / (DD_PI * DoubleDouble::from(self.scale) * (DoubleDouble::from(1.0) + z * z)))
            .rounded()
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x == f64::NEG_INFINITY {
            return 0.0;
        }

        if x == f64::INFINITY {
            return 1.0;
        }

        let z = (DoubleDouble::from(x) - DoubleDouble::from(self.location))
            / DoubleDouble::from(self.scale);

        if z.rounded() < -1.0 {
            ((-DoubleDouble::from(1.0) / z).atan() / DD_PI).rounded()
        } else {
            (DoubleDouble::from(0.5) + z.atan() / DD_PI).rounded()
        }
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x == f64::NEG_INFINITY {
            return 1.0;
        }

        if x == f64::INFINITY {
            return 0.0;
        }

        let z = (DoubleDouble::from(x) - DoubleDouble::from(self.location))
            / DoubleDouble::from(self.scale);

        if z.rounded() > 1.0 {
            ((DoubleDouble::from(1.0) / z).atan() / DD_PI).rounded()
        } else {
            (DoubleDouble::from(0.5) - z.atan() / DD_PI).rounded()
        }
    }

    fn quantile(&self, p: f64) -> Result<f64, StatsError> {
        let p = check_prob(p)?;

        if p == 0.0 {
            return Ok(f64::NEG_INFINITY);
        }

        if p == 1.0 {
            return Ok(f64::INFINITY);
        }

        let dp = DoubleDouble::from(p);
        let sc = DoubleDouble::from(self.scale);
        let offset = if p < 0.25 {
            let (s, c) = (DD_PI * dp).sin_cos();
            -sc * c / s
        } else if p > 0.75 {
            let q = DoubleDouble::from(1.0) - dp;
            let (s, c) = (DD_PI * q).sin_cos();
            sc * c / s
        } else {
            let (s, c) = (DD_PI * (dp - DoubleDouble::from(0.5))).sin_cos();
            sc * s / c
        };

        Ok((DoubleDouble::from(self.location) + offset).rounded())
    }

    fn mean(&self) -> Option<f64> {
        None
    }

    fn variance(&self) -> Option<f64> {
        None
    }

    fn skewness(&self) -> Option<f64> {
        None
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        None
    }
}

/// Laplace (double exponential) distribution $\mathrm{Laplace}(\mu, b)$ ($b > 0$).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Laplace {
    location: f64,
    scale: f64,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Laplace {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct Raw {
            location: f64,
            scale: f64,
        }

        let raw = Raw::deserialize(deserializer)?;
        Self::new(raw.location, raw.scale).map_err(serde::de::Error::custom)
    }
}

impl Laplace {
    /// Construct $\mathrm{Laplace}(\mu, b)$ with finite `location` and positive finite `scale`.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if `location` is non-finite or `scale <= 0` / non-finite.
    pub fn new(location: f64, scale: f64) -> Result<Self, StatsError> {
        if !location.is_finite() || !scale.is_finite() || scale <= 0.0 {
            return Err(StatsError::InvalidParameter);
        }

        Ok(Self { location, scale })
    }

    /// Standard Laplace distribution $\mathrm{Laplace}(0, 1)$.
    #[inline]
    #[must_use]
    pub const fn standard() -> Self {
        Self {
            location: 0.0,
            scale: 1.0,
        }
    }

    /// Location parameter $\mu$.
    #[inline]
    #[must_use]
    pub const fn location(&self) -> f64 {
        self.location
    }

    /// Scale parameter $b$.
    #[inline]
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }
}

impl ContinuousDistribution for Laplace {
    fn ln_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x.is_infinite() {
            return f64::NEG_INFINITY;
        }

        -(2.0 * self.scale).ln() - (x - self.location).abs() / self.scale
    }

    fn pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x.is_infinite() {
            return 0.0;
        }

        (-(x - self.location).abs() / self.scale).exp() / (2.0 * self.scale)
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        let z = (x - self.location) / self.scale;

        if z <= 0.0 {
            0.5 * z.exp()
        } else {
            0.5 - 0.5 * (-z).exp_m1()
        }
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        let z = (x - self.location) / self.scale;

        if z >= 0.0 {
            0.5 * (-z).exp()
        } else {
            0.5 - 0.5 * z.exp_m1()
        }
    }

    fn quantile(&self, p: f64) -> Result<f64, StatsError> {
        let p = check_prob(p)?;

        if p == 0.0 {
            return Ok(f64::NEG_INFINITY);
        }

        if p == 1.0 {
            return Ok(f64::INFINITY);
        }

        if p <= 0.5 {
            Ok(self.location + self.scale * (2.0 * p).ln())
        } else {
            Ok(self.location - self.scale * (2.0 * (1.0 - p)).ln())
        }
    }

    fn mean(&self) -> Option<f64> {
        Some(self.location)
    }

    fn variance(&self) -> Option<f64> {
        Some(2.0 * self.scale * self.scale)
    }

    fn skewness(&self) -> Option<f64> {
        Some(0.0)
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        Some(3.0)
    }
}

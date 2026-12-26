//! Continuous probability distributions in `#![no_std]`.

use core::f64::consts::{FRAC_1_SQRT_2, LN_2, PI};

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Elementary as _;
use broomstick_core::compensated::DoubleDouble;
use broomstick_core::special::{
    betainc, betaincinv, gammainc, gammaincc, lgamma, ln_beta, normal_cdf, normal_inv_cdf, tgamma,
};

use crate::StatsError;

const HALF_LN_2PI: f64 = 0.918_938_533_204_672_8;
const DD_LN_2: DoubleDouble = DoubleDouble::new(LN_2, 2.319_046_813_846_299_6e-17);
const DD_PI: DoubleDouble = DoubleDouble::new(PI, 1.224_646_799_147_353_2e-16);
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
fn check_prob(p: f64) -> Result<f64, StatsError> {
    if p.is_nan() || !(0.0..=1.0).contains(&p) {
        Err(StatsError::InvalidProbability)
    } else {
        Ok(p)
    }
}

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

/// Inverse regularized incomplete gamma `P(a, x) = p` (or `Q(a, x) = q` when `upper`) via
/// Wilson–Hilferty initial guess and safeguarded Halley refinement.
fn gammaincinv_f64(a: f64, p: f64, upper: bool) -> f64 {
    if p == 0.0 {
        return if upper { f64::INFINITY } else { 0.0 };
    }

    if p == 1.0 {
        return if upper { 0.0 } else { f64::INFINITY };
    }

    // Closed-form exact case for a = 1 (Exponential).
    if a == 1.0 {
        return if upper { -p.ln() } else { -(-p).ln_1p() };
    }

    let lg_a = lgamma(a);
    let p_lower = if upper { 1.0 - p } else { p };

    // Initial seed: Wilson–Hilferty cube-root normal approximation for moderate/large a,
    // asymptotic power law for tiny lower tail, or -ln(q) for tiny upper tail.
    let mut x = if !upper && p < 1.0e-6 {
        ((p.ln() + lg_a + a.ln()) / a).exp()
    } else if upper && p < 1.0e-6 && a <= 2.0 {
        -p.ln()
    } else if a > 0.5 {
        let z = if upper {
            -normal_inv_cdf(p)
        } else {
            normal_inv_cdf(p)
        };
        let c = 1.0 / (9.0 * a);
        let t = 1.0 - c + z * c.sqrt();

        if t > 0.0 {
            a * t * t * t
        } else {
            (a * 0.25).max(1.0e-6)
        }
    } else {
        let t = 1.0 - a * (0.253 + a * 0.12);

        if p_lower < t {
            (p_lower / t).powf(1.0 / a)
        } else {
            1.0 - (1.0 - (p_lower - t) / (1.0 - t)).ln()
        }
    };

    if !x.is_finite() || x <= 0.0 {
        x = 1.0e-8;
    }

    // Safeguarded Halley refinement matching P(a, x) = p (or Q(a, x) = p).
    let mut lo = 0.0_f64;
    let mut hi = f64::INFINITY;
    let am1 = a - 1.0;

    for _ in 0..64 {
        let err = if upper {
            // Solve -Q(a, x) + p = 0 so err is strictly increasing in x (matching lower case).
            p - gammaincc(a, x)
        } else {
            gammainc(a, x) - p
        };

        if err == 0.0 {
            break;
        }

        if err < 0.0 {
            lo = lo.max(x);
        } else {
            hi = hi.min(x);
        }

        if hi.is_finite() && hi - lo <= 2.0 * f64::EPSILON * x.max(f64::MIN_POSITIVE) {
            break;
        }

        // Exact derivative dP/dx = -dQ/dx = exp((a-1)*ln(x) - x - lgamma(a)).
        let df = (DoubleDouble::from(am1) * DoubleDouble::from(x).ln()
            - DoubleDouble::from(x)
            - DoubleDouble::from(lg_a))
        .exp()
        .rounded();

        let next = if df.is_finite() && df > 0.0 {
            let newton = err / df;
            // Halley ratio: f''/f' = (a - 1)/x - 1.
            let ratio = am1 / x - 1.0;
            let denom = 1.0 - 0.5 * newton * ratio;
            let step = if denom.is_finite() && denom > 0.25 {
                newton / denom
            } else {
                newton
            };
            let cand = x - step;

            if cand > lo && cand < hi {
                cand
            } else if hi.is_finite() {
                lo.midpoint(hi)
            } else {
                2.0 * x
            }
        } else if hi.is_finite() {
            lo.midpoint(hi)
        } else {
            2.0 * x
        };

        if next == x {
            break;
        }

        let converged = (next - x).abs() <= 0.5 * f64::EPSILON * x.max(f64::MIN_POSITIVE);
        x = next;

        if converged {
            break;
        }
    }

    x
}

/// Chi-squared distribution $\chi^2(k)$ with $k > 0$ degrees of freedom.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ChiSquared {
    df: f64,
}

impl ChiSquared {
    /// Construct $\chi^2(k)$ with `df > 0` degrees of freedom.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if `df <= 0` or non-finite.
    pub fn new(df: f64) -> Result<Self, StatsError> {
        if !df.is_finite() || df <= 0.0 {
            return Err(StatsError::InvalidParameter);
        }

        Ok(Self { df })
    }

    /// Degrees of freedom $k$.
    #[inline]
    #[must_use]
    pub const fn df(&self) -> f64 {
        self.df
    }
}

impl ContinuousDistribution for ChiSquared {
    fn pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x < 0.0 {
            return 0.0;
        }

        if x == 0.0 {
            return if self.df < 2.0 {
                f64::INFINITY
            } else if self.df == 2.0 {
                0.5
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
            return if self.df < 2.0 {
                f64::INFINITY
            } else if self.df == 2.0 {
                -LN_2
            } else {
                f64::NEG_INFINITY
            };
        }

        let half_k = 0.5 * self.df;
        let hk_dd = DoubleDouble::from(half_k);
        let xd = DoubleDouble::from(x);
        let lp = (hk_dd - DoubleDouble::from(1.0)) * xd.ln()
            - xd.halved()
            - hk_dd * DD_LN_2
            - DoubleDouble::from(lgamma(half_k));

        lp.rounded()
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x <= 0.0 {
            return 0.0;
        }

        gammainc(0.5 * self.df, 0.5 * x)
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x <= 0.0 {
            return 1.0;
        }

        gammaincc(0.5 * self.df, 0.5 * x)
    }

    fn quantile(&self, p: f64) -> Result<f64, StatsError> {
        let p = check_prob(p)?;

        if p == 0.0 {
            return Ok(0.0);
        }

        if p == 1.0 {
            return Ok(f64::INFINITY);
        }

        let half_k = 0.5 * self.df;
        let g = if p > 0.5 {
            gammaincinv_f64(half_k, 1.0 - p, true)
        } else {
            gammaincinv_f64(half_k, p, false)
        };

        Ok(2.0 * g)
    }

    fn mean(&self) -> Option<f64> {
        Some(self.df)
    }

    fn variance(&self) -> Option<f64> {
        Some(2.0 * self.df)
    }

    fn skewness(&self) -> Option<f64> {
        Some((8.0 / self.df).sqrt())
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        Some(12.0 / self.df)
    }
}

/// Snedecor's $F$-distribution $F(d_1, d_2)$ with numerator `d1 > 0` and denominator `d2 > 0` degrees of freedom.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FDist {
    d1: f64,
    d2: f64,
}

impl FDist {
    /// Construct $F(d_1, d_2)$ with positive finite degrees of freedom.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if `d1 <= 0`, `d2 <= 0`, or either is non-finite.
    pub fn new(d1: f64, d2: f64) -> Result<Self, StatsError> {
        if !d1.is_finite() || !d2.is_finite() || d1 <= 0.0 || d2 <= 0.0 {
            return Err(StatsError::InvalidParameter);
        }

        Ok(Self { d1, d2 })
    }

    /// Numerator degrees of freedom $d_1$.
    #[inline]
    #[must_use]
    pub const fn d1(&self) -> f64 {
        self.d1
    }

    /// Denominator degrees of freedom $d_2$.
    #[inline]
    #[must_use]
    pub const fn d2(&self) -> f64 {
        self.d2
    }
}

impl ContinuousDistribution for FDist {
    fn pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x < 0.0 {
            return 0.0;
        }

        if x == 0.0 {
            return if self.d1 < 2.0 {
                f64::INFINITY
            } else if self.d1 == 2.0 {
                1.0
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
            return if self.d1 < 2.0 {
                f64::INFINITY
            } else if self.d1 == 2.0 {
                0.0
            } else {
                f64::NEG_INFINITY
            };
        }

        let h1 = 0.5 * self.d1;
        let h2 = 0.5 * self.d2;
        let h1d = DoubleDouble::from(h1);
        let h2d = DoubleDouble::from(h2);
        let d1d = DoubleDouble::from(self.d1);
        let d2d = DoubleDouble::from(self.d2);
        let xd = DoubleDouble::from(x);

        let lp = h1d * d1d.ln() + h2d * d2d.ln() + (h1d - DoubleDouble::from(1.0)) * xd.ln()
            - (h1d + h2d) * (d1d * xd + d2d).ln()
            - DoubleDouble::from(ln_beta(h1, h2));

        lp.rounded()
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x <= 0.0 {
            return 0.0;
        }

        if x.is_infinite() {
            return 1.0;
        }

        let y = (self.d1 * x) / (self.d1 * x + self.d2);

        betainc(0.5 * self.d1, 0.5 * self.d2, y)
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x <= 0.0 {
            return 1.0;
        }

        if x.is_infinite() {
            return 0.0;
        }

        let z = self.d2 / (self.d1 * x + self.d2);

        betainc(0.5 * self.d2, 0.5 * self.d1, z)
    }

    fn quantile(&self, p: f64) -> Result<f64, StatsError> {
        let p = check_prob(p)?;

        if p == 0.0 {
            return Ok(0.0);
        }

        if p == 1.0 {
            return Ok(f64::INFINITY);
        }

        let y = betaincinv(0.5 * self.d1, 0.5 * self.d2, p);

        Ok((self.d2 * y) / (self.d1 * (1.0 - y)))
    }

    fn mean(&self) -> Option<f64> {
        (self.d2 > 2.0).then_some(self.d2 / (self.d2 - 2.0))
    }

    fn variance(&self) -> Option<f64> {
        if self.d2 <= 4.0 {
            return None;
        }

        let dm2 = self.d2 - 2.0;

        Some((2.0 * self.d2 * self.d2 * (self.d1 + dm2)) / (self.d1 * dm2 * dm2 * (self.d2 - 4.0)))
    }

    fn skewness(&self) -> Option<f64> {
        if self.d2 <= 6.0 {
            return None;
        }

        let num = (2.0 * self.d1 + self.d2 - 2.0) * (8.0 * (self.d2 - 4.0)).sqrt();
        let den = (self.d2 - 6.0) * (self.d1 * (self.d1 + self.d2 - 2.0)).sqrt();

        Some(num / den)
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        if self.d2 <= 8.0 {
            return None;
        }

        let num = 12.0
            * (self.d1 * (5.0 * self.d2 - 22.0) * (self.d1 + self.d2 - 2.0)
                + (self.d2 - 4.0) * (self.d2 - 2.0) * (self.d2 - 2.0));
        let den = self.d1 * (self.d2 - 6.0) * (self.d2 - 8.0) * (self.d1 + self.d2 - 2.0);

        Some(num / den)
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

// Keep unused const warning clear when std is enabled vs disabled.
const _: f64 = FRAC_1_SQRT_2;

/// Beta distribution $\mathrm{Beta}(\alpha, \beta)$ on $[0, 1]$ ($\alpha > 0, \beta > 0$).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Beta {
    alpha: f64,
    beta: f64,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Beta {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct Raw {
            alpha: f64,
            beta: f64,
        }

        let raw = Raw::deserialize(deserializer)?;
        Self::new(raw.alpha, raw.beta).map_err(serde::de::Error::custom)
    }
}

impl Beta {
    /// Construct $\mathrm{Beta}(\alpha, \beta)$ with strictly positive finite shape parameters.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if `alpha <= 0`, `beta <= 0`, or non-finite.
    pub fn new(alpha: f64, beta: f64) -> Result<Self, StatsError> {
        if !alpha.is_finite() || alpha <= 0.0 || !beta.is_finite() || beta <= 0.0 {
            return Err(StatsError::InvalidParameter);
        }

        Ok(Self { alpha, beta })
    }

    /// First shape parameter $\alpha$.
    #[inline]
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Second shape parameter $\beta$.
    #[inline]
    #[must_use]
    pub const fn beta(&self) -> f64 {
        self.beta
    }
}

impl Beta {
    fn ln_pdf_dd(&self, x: f64) -> DoubleDouble {
        let a1 = DoubleDouble::from(self.alpha) - DoubleDouble::from(1.0);
        let b1 = DoubleDouble::from(self.beta) - DoubleDouble::from(1.0);
        let lx = DoubleDouble::from(x).ln();
        let l1mx = (-DoubleDouble::from(x)).ln_1p();
        let lnb = lgamma_dd(self.alpha) + lgamma_dd(self.beta) - lgamma_dd(self.alpha + self.beta);

        a1 * lx + b1 * l1mx - lnb
    }
}

impl ContinuousDistribution for Beta {
    fn ln_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x < 0.0 || x > 1.0 {
            return f64::NEG_INFINITY;
        }

        if x == 0.0 {
            return if self.alpha < 1.0 {
                f64::INFINITY
            } else if self.alpha == 1.0 {
                -ln_beta(self.alpha, self.beta)
            } else {
                f64::NEG_INFINITY
            };
        }

        if x == 1.0 {
            return if self.beta < 1.0 {
                f64::INFINITY
            } else if self.beta == 1.0 {
                -ln_beta(self.alpha, self.beta)
            } else {
                f64::NEG_INFINITY
            };
        }

        self.ln_pdf_dd(x).rounded()
    }

    fn pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x < 0.0 || x > 1.0 {
            return 0.0;
        }

        if x == 0.0 || x == 1.0 {
            let lp = self.ln_pdf(x);
            return if lp == f64::NEG_INFINITY {
                0.0
            } else if lp == f64::INFINITY {
                f64::INFINITY
            } else {
                lp.exp()
            };
        }

        self.ln_pdf_dd(x).exp().rounded()
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x <= 0.0 {
            return 0.0;
        }

        if x >= 1.0 {
            return 1.0;
        }

        betainc(self.alpha, self.beta, x)
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x <= 0.0 {
            return 1.0;
        }

        if x >= 1.0 {
            return 0.0;
        }

        betainc(self.beta, self.alpha, 1.0 - x)
    }

    fn quantile(&self, p: f64) -> Result<f64, StatsError> {
        let p = check_prob(p)?;

        if p == 0.0 {
            return Ok(0.0);
        }

        if p == 1.0 {
            return Ok(1.0);
        }

        Ok(betaincinv(self.alpha, self.beta, p))
    }

    fn mean(&self) -> Option<f64> {
        Some(self.alpha / (self.alpha + self.beta))
    }

    fn variance(&self) -> Option<f64> {
        let s = self.alpha + self.beta;
        Some((self.alpha * self.beta) / (s * s * (s + 1.0)))
    }

    fn skewness(&self) -> Option<f64> {
        let s = self.alpha + self.beta;
        Some(
            2.0 * (self.beta - self.alpha) * (s + 1.0).sqrt()
                / ((s + 2.0) * (self.alpha * self.beta).sqrt()),
        )
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        let a = self.alpha;
        let b = self.beta;
        let s = a + b;
        let num = 6.0 * ((a - b) * (a - b) * (s + 1.0) - a * b * (s + 2.0));
        Some(num / (a * b * (s + 2.0) * (s + 3.0)))
    }
}

/// Gamma distribution $\mathrm{Gamma}(k, \beta)$ parameterized by shape $k > 0$
/// and rate $\beta > 0$ (scale $\theta = 1/\beta$).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Gamma {
    shape: f64,
    rate: f64,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Gamma {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct Raw {
            shape: f64,
            rate: f64,
        }

        let raw = Raw::deserialize(deserializer)?;
        Self::new(raw.shape, raw.rate).map_err(serde::de::Error::custom)
    }
}

impl Gamma {
    /// Construct $\mathrm{Gamma}(\text{shape}, \text{rate})$ with positive finite parameters.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if `shape <= 0`, `rate <= 0`, or non-finite.
    pub fn new(shape: f64, rate: f64) -> Result<Self, StatsError> {
        if !shape.is_finite() || shape <= 0.0 || !rate.is_finite() || rate <= 0.0 {
            return Err(StatsError::InvalidParameter);
        }

        Ok(Self { shape, rate })
    }

    /// Construct $\mathrm{Gamma}(\text{shape}, 1 / \text{scale})$ from shape $k > 0$ and scale $\theta > 0$.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if `shape <= 0`, `scale <= 0`, or non-finite.
    pub fn from_shape_scale(shape: f64, scale: f64) -> Result<Self, StatsError> {
        if !shape.is_finite() || shape <= 0.0 || !scale.is_finite() || scale <= 0.0 {
            return Err(StatsError::InvalidParameter);
        }

        Self::new(shape, 1.0 / scale)
    }

    /// Shape parameter $k$.
    #[inline]
    #[must_use]
    pub const fn shape(&self) -> f64 {
        self.shape
    }

    /// Rate parameter $\beta = 1 / \theta$.
    #[inline]
    #[must_use]
    pub const fn rate(&self) -> f64 {
        self.rate
    }
    fn ln_pdf_dd(&self, x: f64) -> DoubleDouble {
        let k = DoubleDouble::from(self.shape);
        let r = DoubleDouble::from(self.rate);
        let xd = DoubleDouble::from(x);

        k * r.ln() - lgamma_dd(self.shape) + (k - DoubleDouble::from(1.0)) * xd.ln() - r * xd
    }
}

impl ContinuousDistribution for Gamma {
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
                self.rate.ln()
            } else {
                f64::NEG_INFINITY
            };
        }

        self.ln_pdf_dd(x).rounded()
    }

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
                self.rate
            } else {
                0.0
            };
        }

        self.ln_pdf_dd(x).exp().rounded()
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x <= 0.0 {
            return 0.0;
        }

        gammainc(self.shape, self.rate * x)
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x <= 0.0 {
            return 1.0;
        }

        gammaincc(self.shape, self.rate * x)
    }

    fn quantile(&self, p: f64) -> Result<f64, StatsError> {
        let p = check_prob(p)?;

        if p == 0.0 {
            return Ok(0.0);
        }

        if p == 1.0 {
            return Ok(f64::INFINITY);
        }

        let g = if p > 0.5 {
            gammaincinv_f64(self.shape, 1.0 - p, true)
        } else {
            gammaincinv_f64(self.shape, p, false)
        };

        Ok(g / self.rate)
    }

    fn mean(&self) -> Option<f64> {
        Some(self.shape / self.rate)
    }

    fn variance(&self) -> Option<f64> {
        Some(self.shape / (self.rate * self.rate))
    }

    fn skewness(&self) -> Option<f64> {
        Some(2.0 / self.shape.sqrt())
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        Some(6.0 / self.shape)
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

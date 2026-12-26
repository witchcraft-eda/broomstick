use core::f64::consts::LN_2;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Elementary as _;
use broomstick_core::compensated::DoubleDouble;
use broomstick_core::special::{
    betainc, betaincinv, gammainc, gammaincc, lgamma, ln_beta, normal_inv_cdf,
};

use crate::StatsError;

use super::{ContinuousDistribution, DD_LN_2, check_prob, lgamma_dd};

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

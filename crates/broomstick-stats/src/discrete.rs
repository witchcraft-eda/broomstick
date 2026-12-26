//! Exact `#![no_std]` discrete probability distributions: [`Binomial`],
//! [`Poisson`], [`Geometric`], and [`NegativeBinomial`].
//!
//! All upper-tail (`sf`) and lower-tail (`cdf`) functions use exact regularized
//! incomplete beta/gamma identities so neither tail suffers `1 - cdf`
//! subtractive cancellation. Pure `#![no_std]` with `#![forbid(unsafe_code)]`.

use broomstick_core::DoubleDouble;
use broomstick_core::special::{betainc, gammainc, gammaincc};
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};

use crate::StatsError;
use crate::distributions::lgamma_dd;

#[inline]
fn check_prob(p: f64) -> Result<f64, StatsError> {
    if p.is_nan() || !(0.0..=1.0).contains(&p) {
        Err(StatsError::InvalidProbability)
    } else {
        Ok(p)
    }
}

/// Common interface for discrete univariate probability distributions over
/// non-negative integer support `k: u64`.
pub trait DiscreteDistribution {
    /// Probability mass function $P(X = k)$.
    fn pmf(&self, k: u64) -> f64;

    /// Natural logarithm of the probability mass function $\ln P(X = k)$.
    fn ln_pmf(&self, k: u64) -> f64;

    /// Cumulative distribution function $F(k) = P(X \le k)$.
    fn cdf(&self, k: u64) -> f64;

    /// Survival (complementary CDF) function $S(k) = P(X > k)$, evaluated
    /// without `1 - cdf` upper-tail cancellation.
    fn sf(&self, k: u64) -> f64;

    /// Lower quantile $\min \{ k \in \mathbb{N} : F(k) \ge p \}$ for $p \in [0, 1]$.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidProbability`] if `p` is `NaN` or outside `[0, 1]`
    /// (or `p == 1.0` for unbounded distributions whose quantile is $+\infty$).
    fn quantile(&self, p: f64) -> Result<u64, StatsError>;

    /// Distribution mean (`E[X]`).
    fn mean(&self) -> f64;

    /// Distribution variance $\operatorname{Var}(X)$.
    fn variance(&self) -> f64;

    /// Distribution standard deviation $\sqrt{\operatorname{Var}(X)}$.
    #[inline]
    fn std_dev(&self) -> f64 {
        self.variance().sqrt()
    }

    /// Distribution skewness, or `None` if degenerate (`variance == 0`).
    fn skewness(&self) -> Option<f64>;

    /// Distribution excess kurtosis, or `None` if degenerate (`variance == 0`).
    fn excess_kurtosis(&self) -> Option<f64>;
}

/// Exact integer binary search for the smallest $k \in [\mathrm{lo}, \mathrm{hi}]$
/// satisfying `cdf(k) >= p` (for `p <= 0.5`) or `sf(k) <= 1 - p` (for `p > 0.5`).
fn discrete_quantile_search(
    mut lo: u64,
    mut hi: u64,
    p: f64,
    cdf: impl Fn(u64) -> f64,
    sf: impl Fn(u64) -> f64,
) -> u64 {
    let use_sf = p > 0.5;
    let q = 1.0 - p;

    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let meets = if use_sf { sf(mid) <= q } else { cdf(mid) >= p };

        if meets {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }

    lo
}

/// Binomial distribution $\mathrm{Bin}(n, p)$ over $k \in \{0, 1, \dots, n\}$.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Binomial {
    n: u64,
    p: f64,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Binomial {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct Raw {
            n: u64,
            p: f64,
        }

        let raw = Raw::deserialize(deserializer)?;
        Self::new(raw.n, raw.p).map_err(serde::de::Error::custom)
    }
}

impl Binomial {
    /// Construct $\mathrm{Bin}(n, p)$ with trial count `n` and success probability `p ∈ [0, 1]`.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if `p` is `NaN` or outside `[0, 1]`.
    pub fn new(n: u64, p: f64) -> Result<Self, StatsError> {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return Err(StatsError::InvalidParameter);
        }

        Ok(Self { n, p })
    }

    /// Trial count $n$.
    #[inline]
    #[must_use]
    pub const fn trials(&self) -> u64 {
        self.n
    }

    /// Success probability $p$.
    #[inline]
    #[must_use]
    pub const fn prob(&self) -> f64 {
        self.p
    }
}

impl Binomial {
    fn ln_pmf_dd(&self, k: u64) -> DoubleDouble {
        let nf = self.n as f64;
        let kf = k as f64;
        let rem = (self.n - k) as f64;
        let dp = DoubleDouble::from(self.p);

        lgamma_dd(nf + 1.0) - lgamma_dd(kf + 1.0) - lgamma_dd(rem + 1.0)
            + DoubleDouble::from(kf) * dp.ln()
            + DoubleDouble::from(rem) * (-dp).ln_1p()
    }
}

impl DiscreteDistribution for Binomial {
    fn ln_pmf(&self, k: u64) -> f64 {
        if k > self.n {
            return f64::NEG_INFINITY;
        }

        if self.p == 0.0 {
            return if k == 0 { 0.0 } else { f64::NEG_INFINITY };
        }

        if self.p == 1.0 {
            return if k == self.n { 0.0 } else { f64::NEG_INFINITY };
        }

        self.ln_pmf_dd(k).rounded()
    }

    fn pmf(&self, k: u64) -> f64 {
        if k > self.n {
            return 0.0;
        }

        if self.p == 0.0 {
            return if k == 0 { 1.0 } else { 0.0 };
        }

        if self.p == 1.0 {
            return if k == self.n { 1.0 } else { 0.0 };
        }

        self.ln_pmf_dd(k).exp().rounded()
    }

    fn cdf(&self, k: u64) -> f64 {
        if k >= self.n {
            return 1.0;
        }

        if self.p == 0.0 {
            return 1.0;
        }

        if self.p == 1.0 {
            return 0.0;
        }

        betainc((self.n - k) as f64, (k + 1) as f64, 1.0 - self.p)
    }

    fn sf(&self, k: u64) -> f64 {
        if k >= self.n {
            return 0.0;
        }

        if self.p == 0.0 {
            return 0.0;
        }

        if self.p == 1.0 {
            return 1.0;
        }

        betainc((k + 1) as f64, (self.n - k) as f64, self.p)
    }

    fn quantile(&self, p: f64) -> Result<u64, StatsError> {
        let p = check_prob(p)?;

        if p == 0.0 || self.n == 0 || self.p == 0.0 {
            return Ok(0);
        }

        if p == 1.0 || self.p == 1.0 {
            return Ok(self.n);
        }

        Ok(discrete_quantile_search(
            0,
            self.n,
            p,
            |k| self.cdf(k),
            |k| self.sf(k),
        ))
    }

    fn mean(&self) -> f64 {
        (self.n as f64) * self.p
    }

    fn variance(&self) -> f64 {
        (self.n as f64) * self.p * (1.0 - self.p)
    }

    fn skewness(&self) -> Option<f64> {
        let v = self.variance();

        if v <= 0.0 {
            None
        } else {
            Some((1.0 - 2.0 * self.p) / v.sqrt())
        }
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        let v = self.variance();

        if v <= 0.0 {
            None
        } else {
            Some((1.0 - 6.0 * self.p * (1.0 - self.p)) / v)
        }
    }
}

/// Poisson distribution $\mathrm{Pois}(\lambda)$ over $k \in \{0, 1, 2, \dots\}$.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Poisson {
    lambda: f64,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Poisson {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct Raw {
            lambda: f64,
        }

        let raw = Raw::deserialize(deserializer)?;
        Self::new(raw.lambda).map_err(serde::de::Error::custom)
    }
}

impl Poisson {
    /// Construct $\mathrm{Pois}(\lambda)$ with strictly positive finite rate $\lambda > 0$.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if `lambda <= 0` or non-finite.
    pub fn new(lambda: f64) -> Result<Self, StatsError> {
        if !lambda.is_finite() || lambda <= 0.0 {
            return Err(StatsError::InvalidParameter);
        }

        Ok(Self { lambda })
    }

    /// Rate parameter $\lambda$.
    #[inline]
    #[must_use]
    pub const fn rate(&self) -> f64 {
        self.lambda
    }
}

impl DiscreteDistribution for Poisson {
    fn ln_pmf(&self, k: u64) -> f64 {
        let kf = k as f64;
        let dl = DoubleDouble::from(self.lambda);
        (DoubleDouble::from(kf) * dl.ln() - dl - lgamma_dd(kf + 1.0)).rounded()
    }

    fn pmf(&self, k: u64) -> f64 {
        let kf = k as f64;
        let dl = DoubleDouble::from(self.lambda);
        (DoubleDouble::from(kf) * dl.ln() - dl - lgamma_dd(kf + 1.0))
            .exp()
            .rounded()
    }

    fn cdf(&self, k: u64) -> f64 {
        gammaincc((k + 1) as f64, self.lambda)
    }

    fn sf(&self, k: u64) -> f64 {
        gammainc((k + 1) as f64, self.lambda)
    }

    fn quantile(&self, p: f64) -> Result<u64, StatsError> {
        let p = check_prob(p)?;

        if p == 0.0 {
            return Ok(0);
        }

        if p == 1.0 {
            return Err(StatsError::InvalidProbability);
        }

        // Bracket upper bound exponentially starting near mean + 4*std.
        let mut hi = (self.lambda + 4.0 * self.lambda.sqrt()).ceil().max(1.0) as u64;
        let use_sf = p > 0.5;
        let q = 1.0 - p;

        while if use_sf {
            self.sf(hi) > q
        } else {
            self.cdf(hi) < p
        } {
            hi = hi.saturating_mul(2).max(hi + 1);

            if hi == u64::MAX {
                break;
            }
        }

        Ok(discrete_quantile_search(
            0,
            hi,
            p,
            |k| self.cdf(k),
            |k| self.sf(k),
        ))
    }

    fn mean(&self) -> f64 {
        self.lambda
    }

    fn variance(&self) -> f64 {
        self.lambda
    }

    fn skewness(&self) -> Option<f64> {
        Some(1.0 / self.lambda.sqrt())
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        Some(1.0 / self.lambda)
    }
}

/// Geometric distribution over failure counts $k \in \{0, 1, 2, \dots\}$ before
/// the first success: $P(X = k) = (1 - p)^k p$ ($p \in (0, 1]$).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Geometric {
    p: f64,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Geometric {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct Raw {
            p: f64,
        }

        let raw = Raw::deserialize(deserializer)?;
        Self::new(raw.p).map_err(serde::de::Error::custom)
    }
}

impl Geometric {
    /// Construct a geometric distribution with success probability `p ∈ (0, 1]`.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if `p` is non-finite or outside `(0, 1]`.
    pub fn new(p: f64) -> Result<Self, StatsError> {
        if !p.is_finite() || p <= 0.0 || p > 1.0 {
            return Err(StatsError::InvalidParameter);
        }

        Ok(Self { p })
    }

    /// Success probability $p$.
    #[inline]
    #[must_use]
    pub const fn prob(&self) -> f64 {
        self.p
    }
}

impl DiscreteDistribution for Geometric {
    fn ln_pmf(&self, k: u64) -> f64 {
        if self.p == 1.0 {
            return if k == 0 { 0.0 } else { f64::NEG_INFINITY };
        }

        let dp = DoubleDouble::from(self.p);
        (DoubleDouble::from(k as f64) * (-dp).ln_1p() + dp.ln()).rounded()
    }

    fn pmf(&self, k: u64) -> f64 {
        if self.p == 1.0 {
            return if k == 0 { 1.0 } else { 0.0 };
        }

        let dp = DoubleDouble::from(self.p);
        (DoubleDouble::from(k as f64) * (-dp).ln_1p() + dp.ln())
            .exp()
            .rounded()
    }

    fn cdf(&self, k: u64) -> f64 {
        if self.p == 1.0 {
            return 1.0;
        }

        if k == 0 {
            return self.p;
        }

        let kp1 = broomstick_core::DoubleDouble::from((k + 1) as f64);
        let lq = (-broomstick_core::DoubleDouble::from(self.p)).ln_1p();
        (-(kp1 * lq).exp_m1()).rounded()
    }

    fn sf(&self, k: u64) -> f64 {
        if self.p == 1.0 {
            return 0.0;
        }

        if k == 0 {
            return 1.0 - self.p;
        }

        let kp1 = broomstick_core::DoubleDouble::from((k + 1) as f64);
        let lq = (-broomstick_core::DoubleDouble::from(self.p)).ln_1p();
        (kp1 * lq).exp().rounded()
    }

    fn quantile(&self, p: f64) -> Result<u64, StatsError> {
        let p = check_prob(p)?;

        if p == 0.0 || self.p == 1.0 {
            return Ok(0);
        }

        if p == 1.0 {
            return Err(StatsError::InvalidProbability);
        }

        // Exact closed-form: 1 - (1 - self.p)^(k + 1) >= p => k + 1 >= ln(1 - p) / ln(1 - self.p).
        let raw = (-p).ln_1p() / (-self.p).ln_1p();
        let mut k = (raw.ceil() - 1.0).max(0.0) as u64;

        // Guard against floating-point boundary off-by-one.
        while k > 0 && self.cdf(k - 1) >= p {
            k -= 1;
        }

        while self.cdf(k) < p {
            k = k.saturating_add(1);
        }

        Ok(k)
    }

    fn mean(&self) -> f64 {
        (1.0 - self.p) / self.p
    }

    fn variance(&self) -> f64 {
        (1.0 - self.p) / (self.p * self.p)
    }

    fn skewness(&self) -> Option<f64> {
        if self.p == 1.0 {
            None
        } else {
            Some((2.0 - self.p) / (1.0 - self.p).sqrt())
        }
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        if self.p == 1.0 {
            None
        } else {
            Some(6.0 + (self.p * self.p) / (1.0 - self.p))
        }
    }
}

/// Negative Binomial distribution $\mathrm{NB}(r, p)$ over failure counts
/// $k \in \{0, 1, 2, \dots\}$ before $r > 0$ successes with success probability
/// $p \in (0, 1]$:
///
/// $$P(X = k) = \frac{\Gamma(k + r)}{\Gamma(k + 1)\Gamma(r)} p^r (1 - p)^k.$$
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct NegativeBinomial {
    r: f64,
    p: f64,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for NegativeBinomial {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct Raw {
            r: f64,
            p: f64,
        }

        let raw = Raw::deserialize(deserializer)?;
        Self::new(raw.r, raw.p).map_err(serde::de::Error::custom)
    }
}

impl NegativeBinomial {
    /// Construct $\mathrm{NB}(r, p)$ with positive real stopping parameter `r > 0`
    /// and success probability `p ∈ (0, 1]`.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if `r <= 0`, `p <= 0`, `p > 1`, or non-finite.
    pub fn new(r: f64, p: f64) -> Result<Self, StatsError> {
        if !r.is_finite() || r <= 0.0 || !p.is_finite() || p <= 0.0 || p > 1.0 {
            return Err(StatsError::InvalidParameter);
        }

        Ok(Self { r, p })
    }

    /// Success target parameter $r > 0$.
    #[inline]
    #[must_use]
    pub const fn r(&self) -> f64 {
        self.r
    }

    /// Success probability $p \in (0, 1]$.
    #[inline]
    #[must_use]
    pub const fn prob(&self) -> f64 {
        self.p
    }
}

impl NegativeBinomial {
    fn ln_pmf_dd(&self, k: u64) -> DoubleDouble {
        let kf = k as f64;
        let dp = DoubleDouble::from(self.p);

        lgamma_dd(kf + self.r) - lgamma_dd(kf + 1.0) - lgamma_dd(self.r)
            + DoubleDouble::from(self.r) * dp.ln()
            + DoubleDouble::from(kf) * (-dp).ln_1p()
    }
}

impl DiscreteDistribution for NegativeBinomial {
    fn ln_pmf(&self, k: u64) -> f64 {
        if self.p == 1.0 {
            return if k == 0 { 0.0 } else { f64::NEG_INFINITY };
        }

        self.ln_pmf_dd(k).rounded()
    }

    fn pmf(&self, k: u64) -> f64 {
        if self.p == 1.0 {
            return if k == 0 { 1.0 } else { 0.0 };
        }

        self.ln_pmf_dd(k).exp().rounded()
    }

    fn cdf(&self, k: u64) -> f64 {
        if self.p == 1.0 {
            return 1.0;
        }

        betainc(self.r, (k + 1) as f64, self.p)
    }

    fn sf(&self, k: u64) -> f64 {
        if self.p == 1.0 {
            return 0.0;
        }

        betainc((k + 1) as f64, self.r, 1.0 - self.p)
    }

    fn quantile(&self, p: f64) -> Result<u64, StatsError> {
        let p = check_prob(p)?;

        if p == 0.0 || self.p == 1.0 {
            return Ok(0);
        }

        if p == 1.0 {
            return Err(StatsError::InvalidProbability);
        }

        let mean = self.mean();
        let sd = self.std_dev();
        let mut hi = (mean + 4.0 * sd).ceil().max(1.0) as u64;
        let use_sf = p > 0.5;
        let q = 1.0 - p;

        while if use_sf {
            self.sf(hi) > q
        } else {
            self.cdf(hi) < p
        } {
            hi = hi.saturating_mul(2).max(hi + 1);

            if hi == u64::MAX {
                break;
            }
        }

        Ok(discrete_quantile_search(
            0,
            hi,
            p,
            |k| self.cdf(k),
            |k| self.sf(k),
        ))
    }

    fn mean(&self) -> f64 {
        self.r * (1.0 - self.p) / self.p
    }

    fn variance(&self) -> f64 {
        self.r * (1.0 - self.p) / (self.p * self.p)
    }

    fn skewness(&self) -> Option<f64> {
        if self.p == 1.0 {
            None
        } else {
            Some((2.0 - self.p) / (self.r * (1.0 - self.p)).sqrt())
        }
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        if self.p == 1.0 {
            None
        } else {
            Some(6.0 / self.r + (self.p * self.p) / (self.r * (1.0 - self.p)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discrete_distributions_satisfy_pmf_cdf_sf_quantile_and_moment_identities() {
        // Binomial(20, 0.3): sum PMF == 1, cdf + sf == 1, quantile inverts cdf.
        let b = Binomial::new(20, 0.3).unwrap();
        let sum_b: f64 = (0..=20).map(|k| b.pmf(k)).sum();
        assert!((sum_b - 1.0).abs() < 1e-13);

        for k in 0..=20 {
            assert!((b.cdf(k) + b.sf(k) - 1.0).abs() < 1e-13);
        }

        for p in [0.01, 0.1, 0.5, 0.9, 0.999] {
            let k = b.quantile(p).unwrap();
            assert!(b.cdf(k) >= p);
            if k > 0 {
                assert!(b.cdf(k - 1) < p);
            }
        }

        // Poisson(7.5): mean = var = 7.5, cdf + sf == 1.
        let pois = Poisson::new(7.5).unwrap();
        assert_eq!(pois.mean(), 7.5);
        assert_eq!(pois.variance(), 7.5);
        for k in [0, 3, 7, 15, 30] {
            assert!((pois.cdf(k) + pois.sf(k) - 1.0).abs() < 1e-13);
        }
        let qp = pois.quantile(0.95).unwrap();
        assert!(pois.cdf(qp) >= 0.95 && pois.cdf(qp - 1) < 0.95);

        // Geometric(0.25) matches NegativeBinomial(1.0, 0.25) identically!
        let g = Geometric::new(0.25).unwrap();
        let nb1 = NegativeBinomial::new(1.0, 0.25).unwrap();

        for k in 0..=15 {
            assert!((g.pmf(k) - nb1.pmf(k)).abs() < 1e-14);
            assert!((g.cdf(k) - nb1.cdf(k)).abs() < 1e-14);
            assert!((g.sf(k) - nb1.sf(k)).abs() < 1e-14);
        }

        for p in [0.05, 0.25, 0.5, 0.85, 0.99] {
            assert_eq!(g.quantile(p).unwrap(), nb1.quantile(p).unwrap());
        }

        // NegativeBinomial(4.5, 0.4) fractional r.
        let nb = NegativeBinomial::new(4.5, 0.4).unwrap();
        let qnb = nb.quantile(0.9).unwrap();
        assert!(nb.cdf(qnb) >= 0.9 && nb.cdf(qnb - 1) < 0.9);
    }
}

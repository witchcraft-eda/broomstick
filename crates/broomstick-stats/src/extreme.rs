//! Extreme-value distributions (`Gpd`, `Gev`) and Peaks-Over-Threshold (POT)
//! tail fitting (`fit_pot_pwm`, `fit_pot_mle`) for high-sigma (`5σ–6σ`) yield
//! extrapolation in `#![no_std]` (+ optional `alloc` for data fitting).

#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::f64::consts::{EULER_GAMMA, PI};

use broomstick_core::special::tgamma;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};

use crate::{ContinuousDistribution, StatsError};

/// Evaluate $\ln(1 + \xi z) / \xi$ smoothly as $\xi \to 0$ without cancellation.
#[inline]
fn log1p_over_xi(xi: f64, z: f64) -> f64 {
    let t = xi * z;

    if t.abs() < 1e-7 {
        z * (1.0 - t * (0.5 - t * (1.0 / 3.0 - 0.25 * t)))
    } else {
        t.ln_1p() / xi
    }
}

/// Evaluate $(\exp(a) - 1) / \xi$ where $a = \xi \cdot s$, smoothly as $\xi \to 0$.
#[inline]
fn expm1_scaled_over_xi(xi: f64, s: f64) -> f64 {
    let a = xi * s;

    if a.abs() < 1e-7 {
        s * (1.0 + a * (0.5 + a * (1.0 / 6.0 + a / 24.0)))
    } else {
        a.exp_m1() / xi
    }
}

/// Generalized Pareto Distribution $\operatorname{GPD}(\mu, \sigma, \xi)$ for
/// Peaks-Over-Threshold (POT) tail modeling.
///
/// Support is $x \ge \mu$ when $\xi \ge 0$ and $\mu \le x \le \mu - \sigma / \xi$
/// when $\xi < 0$. Reduces smoothly to $\operatorname{Exponential}(\mu, \sigma)$
/// as $\xi \to 0$.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Gpd {
    location: f64,
    scale: f64,
    shape: f64,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Gpd {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct RawGpd {
            location: f64,
            scale: f64,
            shape: f64,
        }

        let raw = RawGpd::deserialize(deserializer)?;
        Self::new(raw.location, raw.scale, raw.shape).map_err(serde::de::Error::custom)
    }
}

impl Gpd {
    /// Construct $\operatorname{GPD}(\mu, \sigma, \xi)$ with finite `location`,
    /// positive finite `scale`, and finite `shape`.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if parameters are non-finite or `scale <= 0`.
    pub fn new(location: f64, scale: f64, shape: f64) -> Result<Self, StatsError> {
        if !location.is_finite() || !scale.is_finite() || scale <= 0.0 || !shape.is_finite() {
            return Err(StatsError::InvalidParameter);
        }

        Ok(Self {
            location,
            scale,
            shape,
        })
    }

    /// Location (threshold) parameter $\mu$.
    #[inline]
    #[must_use]
    pub const fn location(&self) -> f64 {
        self.location
    }

    /// Positive scale parameter $\sigma$.
    #[inline]
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }

    /// Tail shape parameter $\xi$.
    #[inline]
    #[must_use]
    pub const fn shape(&self) -> f64 {
        self.shape
    }

    /// Upper-tail quantile $S^{-1}(q) = F^{-1}(1 - q)$ for exceedance probability
    /// $q \in [0, 1]$, free of `1 - q` cancellation down to $q = 10^{-300}$.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidProbability`] if `q` is `NaN` or outside `[0, 1]`.
    pub fn sf_quantile(&self, q: f64) -> Result<f64, StatsError> {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return Err(StatsError::InvalidProbability);
        }

        if q == 1.0 {
            return Ok(self.location);
        }

        if q == 0.0 {
            return Ok(if self.shape < 0.0 {
                self.location - self.scale / self.shape
            } else {
                f64::INFINITY
            });
        }

        let neg_ln_q = -q.ln();
        let offset = expm1_scaled_over_xi(self.shape, neg_ln_q);

        Ok(self.location + self.scale * offset)
    }
}

impl ContinuousDistribution for Gpd {
    fn pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        let lp = self.ln_pdf(x);

        if lp == f64::NEG_INFINITY {
            0.0
        } else {
            lp.exp()
        }
    }

    fn ln_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x < self.location {
            return f64::NEG_INFINITY;
        }

        let z = (x - self.location) / self.scale;
        let t = self.shape * z;

        if t <= -1.0 {
            return f64::NEG_INFINITY;
        }

        let ln_sf = -log1p_over_xi(self.shape, z);
        -self.scale.ln() - t.ln_1p() + ln_sf
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x <= self.location {
            return 0.0;
        }

        let z = (x - self.location) / self.scale;
        let t = self.shape * z;

        if t <= -1.0 {
            return 1.0;
        }

        let ln_sf = -log1p_over_xi(self.shape, z);
        -ln_sf.exp_m1()
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        if x <= self.location {
            return 1.0;
        }

        let z = (x - self.location) / self.scale;
        let t = self.shape * z;

        if t <= -1.0 {
            return 0.0;
        }

        (-log1p_over_xi(self.shape, z)).exp()
    }

    fn quantile(&self, p: f64) -> Result<f64, StatsError> {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return Err(StatsError::InvalidProbability);
        }

        if p == 0.0 {
            return Ok(self.location);
        }

        if p == 1.0 {
            return Ok(if self.shape < 0.0 {
                self.location - self.scale / self.shape
            } else {
                f64::INFINITY
            });
        }

        let neg_ln_1mp = -(-p).ln_1p();
        let offset = expm1_scaled_over_xi(self.shape, neg_ln_1mp);

        Ok(self.location + self.scale * offset)
    }

    fn mean(&self) -> Option<f64> {
        if self.shape < 1.0 {
            Some(self.location + self.scale / (1.0 - self.shape))
        } else {
            None
        }
    }

    fn variance(&self) -> Option<f64> {
        if self.shape < 0.5 {
            let d = 1.0 - self.shape;
            Some((self.scale * self.scale) / (d * d * (1.0 - 2.0 * self.shape)))
        } else {
            None
        }
    }

    fn skewness(&self) -> Option<f64> {
        if self.shape < 1.0 / 3.0 {
            let num = 2.0 * (1.0 + self.shape) * (1.0 - 2.0 * self.shape).sqrt();
            Some(num / (1.0 - 3.0 * self.shape))
        } else {
            None
        }
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        if self.shape < 0.25 {
            let xi = self.shape;
            let k = 3.0 * (1.0 - 2.0 * xi) * (2.0 * xi * xi + xi + 3.0)
                / ((1.0 - 3.0 * xi) * (1.0 - 4.0 * xi));
            Some(k - 3.0)
        } else {
            None
        }
    }
}

/// Generalized Extreme Value Distribution $\operatorname{GEV}(\mu, \sigma, \xi)$
/// unifying Gumbel ($\xi = 0$), Fréchet ($\xi > 0$), and Weibull ($\xi < 0$)
/// block-maxima families.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Gev {
    location: f64,
    scale: f64,
    shape: f64,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Gev {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct RawGev {
            location: f64,
            scale: f64,
            shape: f64,
        }

        let raw = RawGev::deserialize(deserializer)?;
        Self::new(raw.location, raw.scale, raw.shape).map_err(serde::de::Error::custom)
    }
}

impl Gev {
    /// Construct $\operatorname{GEV}(\mu, \sigma, \xi)$ with finite `location`,
    /// positive finite `scale`, and finite `shape`.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if parameters are non-finite or `scale <= 0`.
    pub fn new(location: f64, scale: f64, shape: f64) -> Result<Self, StatsError> {
        if !location.is_finite() || !scale.is_finite() || scale <= 0.0 || !shape.is_finite() {
            return Err(StatsError::InvalidParameter);
        }

        Ok(Self {
            location,
            scale,
            shape,
        })
    }

    /// Location parameter $\mu$.
    #[inline]
    #[must_use]
    pub const fn location(&self) -> f64 {
        self.location
    }

    /// Positive scale parameter $\sigma$.
    #[inline]
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }

    /// Shape parameter $\xi$ (`0.0` for Gumbel).
    #[inline]
    #[must_use]
    pub const fn shape(&self) -> f64 {
        self.shape
    }

    /// Upper-tail quantile $S^{-1}(q) = F^{-1}(1 - q)$ for exceedance probability
    /// $q \in [0, 1]$, cancellation-free down to $q = 10^{-15}$.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidProbability`] if `q` is `NaN` or outside `[0, 1]`.
    pub fn sf_quantile(&self, q: f64) -> Result<f64, StatsError> {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return Err(StatsError::InvalidProbability);
        }

        if q == 0.0 {
            return Ok(if self.shape < 0.0 {
                self.location - self.scale / self.shape
            } else {
                f64::INFINITY
            });
        }

        if q == 1.0 {
            return Ok(if self.shape > 0.0 {
                self.location - self.scale / self.shape
            } else {
                f64::NEG_INFINITY
            });
        }

        // w = -ln(1 - q) = -ln1p(-q) > 0; Q = mu + sigma * (w^{-xi} - 1) / xi.
        let w = -(-q).ln_1p();
        let offset = expm1_scaled_over_xi(self.shape, -w.ln());

        Ok(self.location + self.scale * offset)
    }
}

impl ContinuousDistribution for Gev {
    fn pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        let lp = self.ln_pdf(x);

        if lp == f64::NEG_INFINITY {
            0.0
        } else {
            lp.exp()
        }
    }

    fn ln_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        let z = (x - self.location) / self.scale;
        let arg = self.shape * z;

        if arg <= -1.0 {
            return f64::NEG_INFINITY;
        }

        let ln_t = -log1p_over_xi(self.shape, z);
        let t = ln_t.exp();

        if t.is_infinite() {
            return f64::NEG_INFINITY;
        }

        -self.scale.ln() + (1.0 + self.shape) * ln_t - t
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        let z = (x - self.location) / self.scale;
        let arg = self.shape * z;

        if arg <= -1.0 {
            return if self.shape > 0.0 { 0.0 } else { 1.0 };
        }

        let t = (-log1p_over_xi(self.shape, z)).exp();
        (-t).exp()
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }

        let z = (x - self.location) / self.scale;
        let arg = self.shape * z;

        if arg <= -1.0 {
            return if self.shape > 0.0 { 1.0 } else { 0.0 };
        }

        let t = (-log1p_over_xi(self.shape, z)).exp();
        -(-t).exp_m1()
    }

    fn quantile(&self, p: f64) -> Result<f64, StatsError> {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return Err(StatsError::InvalidProbability);
        }

        if p == 0.0 {
            return Ok(if self.shape > 0.0 {
                self.location - self.scale / self.shape
            } else {
                f64::NEG_INFINITY
            });
        }

        if p == 1.0 {
            return Ok(if self.shape < 0.0 {
                self.location - self.scale / self.shape
            } else {
                f64::INFINITY
            });
        }

        let w = -p.ln();
        let offset = expm1_scaled_over_xi(self.shape, -w.ln());

        Ok(self.location + self.scale * offset)
    }

    fn mean(&self) -> Option<f64> {
        if self.shape >= 1.0 {
            return None;
        }

        if self.shape.abs() < 1e-8 {
            Some(self.location + self.scale * EULER_GAMMA)
        } else {
            let g1 = tgamma(1.0 - self.shape);
            Some(self.location + self.scale * (g1 - 1.0) / self.shape)
        }
    }

    fn variance(&self) -> Option<f64> {
        if self.shape >= 0.5 {
            return None;
        }

        if self.shape.abs() < 1e-6 {
            Some(self.scale * self.scale * (PI * PI / 6.0))
        } else {
            let g1 = tgamma(1.0 - self.shape);
            let g2 = tgamma(1.0 - 2.0 * self.shape);
            Some(self.scale * self.scale * (g2 - g1 * g1) / (self.shape * self.shape))
        }
    }

    fn skewness(&self) -> Option<f64> {
        if self.shape >= 1.0 / 3.0 {
            return None;
        }

        if self.shape.abs() < 1e-5 {
            // Exact Gumbel skewness: 12 * sqrt(6) * zeta(3) / pi^3.
            Some(1.139_547_099_404_648_6)
        } else {
            let sgn = if self.shape > 0.0 { 1.0 } else { -1.0 };
            let g1 = tgamma(1.0 - self.shape);
            let g2 = tgamma(1.0 - 2.0 * self.shape);
            let g3 = tgamma(1.0 - 3.0 * self.shape);
            let num = g3 - 3.0 * g2 * g1 + 2.0 * g1 * g1 * g1;
            let den = (g2 - g1 * g1).powf(1.5);
            Some(sgn * num / den)
        }
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        if self.shape >= 0.25 {
            return None;
        }

        if self.shape.abs() < 1e-4 {
            // Exact Gumbel excess kurtosis: 12 / 5 = 2.4.
            Some(2.4)
        } else {
            let g1 = tgamma(1.0 - self.shape);
            let g2 = tgamma(1.0 - 2.0 * self.shape);
            let g3 = tgamma(1.0 - 3.0 * self.shape);
            let g4 = tgamma(1.0 - 4.0 * self.shape);
            let num = g4 - 4.0 * g3 * g1 + 6.0 * g2 * g1 * g1 - 3.0 * g1.powi(4);
            let den = (g2 - g1 * g1) * (g2 - g1 * g1);
            Some(num / den - 3.0)
        }
    }
}

/// Fitted Peaks-Over-Threshold (POT) tail model pairing an empirical exceedance
/// rate $\hat{p}_u = k / N$ with a fitted [`Gpd`] over exceedances $x - u > 0$.
#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PotFit {
    /// Fitted Generalized Pareto Distribution anchored at `threshold`.
    pub gpd: Gpd,
    /// Threshold $u$ above which exceedances were modeled.
    pub threshold: f64,
    /// Total number of raw observations $N$.
    pub total_samples: usize,
    /// Number of observations strictly exceeding `threshold`.
    pub exceedances: usize,
    /// Empirical exceedance rate $\hat{p}_u = k / N$.
    pub exceedance_rate: f64,
}

#[cfg(feature = "alloc")]
impl PotFit {
    /// Extrapolate an extreme upper-tail quantile at total exceedance probability
    /// `tail_prob` (e.g. $p \in [10^{-12}, 10^{-3}]$ with `tail_prob <= exceedance_rate`).
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidProbability`] if `tail_prob` is outside `(0, exceedance_rate]`.
    pub fn tail_quantile(&self, tail_prob: f64) -> Result<f64, StatsError> {
        if !tail_prob.is_finite() || tail_prob <= 0.0 || tail_prob > self.exceedance_rate {
            return Err(StatsError::InvalidProbability);
        }

        let conditional_q = (tail_prob / self.exceedance_rate).clamp(0.0, 1.0);
        self.gpd.sf_quantile(conditional_q)
    }

    /// Estimate the total tail exceedance probability $P(X > x)$ for $x \ge u$.
    #[must_use]
    pub fn tail_probability(&self, x: f64) -> f64 {
        self.exceedance_rate * self.gpd.sf(x)
    }
}

#[cfg(feature = "alloc")]
fn extract_sorted_exceedances(data: &[f64], threshold: f64) -> Result<Vec<f64>, StatsError> {
    if data.is_empty() {
        return Err(StatsError::InvalidSampleCount);
    }

    if !threshold.is_finite() {
        return Err(StatsError::InvalidParameter);
    }

    let mut exc = Vec::new();

    for &x in data {
        if !x.is_finite() {
            return Err(StatsError::InvalidParameter);
        }

        if x > threshold {
            exc.push(x - threshold);
        }
    }

    if exc.len() < 3 {
        return Err(StatsError::InvalidSampleCount);
    }

    exc.sort_by(f64::total_cmp);
    Ok(exc)
}

/// Fit a Peaks-Over-Threshold [`Gpd`] tail model via unbiased Probability
/// Weighted Moments (Hosking & Wallis, 1987).
///
/// Requires at least 3 finite observations strictly exceeding `threshold`.
///
/// # Errors
///
/// Returns [`StatsError::InvalidSampleCount`] if fewer than 3 exceedances exist,
/// or [`StatsError::InvalidParameter`] if inputs are non-finite or degenerate.
#[cfg(feature = "alloc")]
pub fn fit_pot_pwm(data: &[f64], threshold: f64) -> Result<PotFit, StatsError> {
    let exc = extract_sorted_exceedances(data, threshold)?;
    let k = exc.len();
    let kf = k as f64;

    let mut a0 = 0.0_f64;
    let mut a1 = 0.0_f64;

    for (i, &y) in exc.iter().enumerate() {
        a0 += y;
        let w = ((k - 1 - i) as f64) / ((k - 1) as f64);
        a1 += w * y;
    }

    a0 /= kf;
    a1 /= kf;

    let denom = a0 - 2.0 * a1;

    if denom <= 0.0 || !denom.is_finite() {
        return Err(StatsError::InvalidParameter);
    }

    let shape = 2.0 - a0 / denom;
    let scale = 2.0 * a0 * a1 / denom;
    let gpd = Gpd::new(threshold, scale, shape)?;

    Ok(PotFit {
        gpd,
        threshold,
        total_samples: data.len(),
        exceedances: k,
        exceedance_rate: kf / (data.len() as f64),
    })
}

/// Evaluate Grimshaw (1993) 1D profile log-likelihood $\ell_p(\theta)$ at
/// $\theta = \xi / \sigma > -1 / y_{\max}$.
#[cfg(feature = "alloc")]
fn pot_profile_ll(exc: &[f64], theta: f64) -> Option<(f64, f64, f64)> {
    let k = exc.len() as f64;

    if theta.abs() < 1e-10 {
        let mean = exc.iter().sum::<f64>() / k;

        if mean <= 0.0 || !mean.is_finite() {
            return None;
        }

        let ll = -k * (mean.ln() + 1.0);
        return Some((ll, mean, 0.0));
    }

    let mut sum_ln = 0.0_f64;

    for &y in exc {
        let t = theta * y;

        if t <= -1.0 {
            return None;
        }

        sum_ln += t.ln_1p();
    }

    let xi = sum_ln / k;
    let sigma = xi / theta;

    if sigma <= 0.0 || !sigma.is_finite() || !xi.is_finite() {
        return None;
    }

    let ll = -k * (sigma.ln() + xi + 1.0);

    if ll.is_finite() {
        Some((ll, sigma, xi))
    } else {
        None
    }
}

/// Fit a Peaks-Over-Threshold [`Gpd`] tail model via Grimshaw (1993) 1D profile
/// Maximum Likelihood Estimation (MLE), seeded from PWM and refined by
/// multi-interval golden-section search.
///
/// # Errors
///
/// Returns [`StatsError::InvalidSampleCount`] if fewer than 3 exceedances exist,
/// or [`StatsError::InvalidParameter`] if inputs are non-finite or MLE fails to converge.
#[cfg(feature = "alloc")]
pub fn fit_pot_mle(data: &[f64], threshold: f64) -> Result<PotFit, StatsError> {
    let exc = extract_sorted_exceedances(data, threshold)?;
    let k = exc.len();
    let y_max = exc[k - 1];
    let y_mean = exc.iter().sum::<f64>() / (k as f64);

    if y_max <= 0.0 || y_mean <= 0.0 {
        return Err(StatsError::InvalidParameter);
    }

    // Feasible domain for theta = xi / sigma is (-1 / y_max, +inf).
    // Search on a log-warped grid spanning negative and positive theta, then refine around peak.
    let lo_lim = -1.0 / y_max * (1.0 - 1e-9);
    let hi_lim = 50.0 / y_mean;

    let mut grid = Vec::with_capacity(96);
    grid.push(0.0_f64);

    for i in 1..=32 {
        let frac = (i as f64) / 33.0;
        let t_neg = lo_lim * (1.0 - (1.0 - frac).powi(3));
        grid.push(t_neg);
    }

    for i in 1..=48 {
        let frac = (i as f64) / 48.0;
        let t_pos = (1e-6 / y_mean) * ((hi_lim / (1e-6 / y_mean)).powf(frac));
        grid.push(t_pos);
    }

    if let Ok(pwm) = fit_pot_pwm(data, threshold) {
        let t_pwm = pwm.gpd.shape() / pwm.gpd.scale();

        if t_pwm > lo_lim && t_pwm < hi_lim {
            grid.push(t_pwm);
        }
    }

    grid.sort_by(f64::total_cmp);

    let mut best_idx = 0_usize;
    let mut best_ll = f64::NEG_INFINITY;

    for (idx, &t) in grid.iter().enumerate() {
        if let Some((ll, _, _)) = pot_profile_ll(&exc, t)
            && ll > best_ll
        {
            best_ll = ll;
            best_idx = idx;
        }
    }

    let mut a = if best_idx > 0 {
        grid[best_idx - 1]
    } else {
        lo_lim
    };
    let mut b = if best_idx + 1 < grid.len() {
        grid[best_idx + 1]
    } else {
        hi_lim
    };

    // Golden-section maximization of 1D profile log-likelihood on [a, b].
    let inv_phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let inv_phi2 = 1.0 - inv_phi;

    let mut c = a + inv_phi2 * (b - a);
    let mut d = a + inv_phi * (b - a);
    let mut fc = pot_profile_ll(&exc, c)
        .map(|v| v.0)
        .unwrap_or(f64::NEG_INFINITY);
    let mut fd = pot_profile_ll(&exc, d)
        .map(|v| v.0)
        .unwrap_or(f64::NEG_INFINITY);

    for _ in 0..80 {
        if (b - a).abs() <= 1e-13 * (a.abs() + b.abs() + 1.0) {
            break;
        }

        if fc < fd {
            a = c;
            c = d;
            fc = fd;
            d = a + inv_phi * (b - a);
            fd = pot_profile_ll(&exc, d)
                .map(|v| v.0)
                .unwrap_or(f64::NEG_INFINITY);
        } else {
            b = d;
            d = c;
            fd = fc;
            c = a + inv_phi2 * (b - a);
            fc = pot_profile_ll(&exc, c)
                .map(|v| v.0)
                .unwrap_or(f64::NEG_INFINITY);
        }
    }

    let theta_opt = a.midpoint(b);
    let (_, scale, shape) = pot_profile_ll(&exc, theta_opt).ok_or(StatsError::InvalidParameter)?;
    let gpd = Gpd::new(threshold, scale, shape)?;

    Ok(PotFit {
        gpd,
        threshold,
        total_samples: data.len(),
        exceedances: k,
        exceedance_rate: (k as f64) / (data.len() as f64),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpd_and_gev_smooth_limits_and_high_quantiles() {
        // GPD(0, 2, 0) == Exponential(rate = 0.5).
        let g0 = Gpd::new(0.0, 2.0, 0.0).unwrap();
        let g_tiny = Gpd::new(0.0, 2.0, 1e-12).unwrap();

        assert!((g0.cdf(2.0) - (1.0 - (-1.0_f64).exp())).abs() < 1e-15);
        assert!((g0.sf(2.0) - (-1.0_f64).exp()).abs() < 1e-15);
        assert!((g0.sf_quantile(1e-12).unwrap() - g_tiny.sf_quantile(1e-12).unwrap()).abs() < 1e-8);
        assert!((g0.mean().unwrap() - 2.0).abs() < 1e-15);
        assert!((g0.variance().unwrap() - 4.0).abs() < 1e-15);

        // Heavy-tailed GPD(1, 0.5, 0.2): sf(sf_quantile(q)) == q down to 1e-12!
        let gp = Gpd::new(1.0, 0.5, 0.2).unwrap();

        for q in [1e-3, 1e-6, 1e-9, 1e-12] {
            let x = gp.sf_quantile(q).unwrap();
            let got = gp.sf(x);

            assert!((got - q).abs() <= 1e-12 * q, "GPD q={q}: got={got}");
        }

        // GEV(0, 1, 0) (Gumbel) vs tiny xi = 1e-12.
        let gev0 = Gev::new(0.0, 1.0, 0.0).unwrap();
        let gev_t = Gev::new(0.0, 1.0, 1e-12).unwrap();
        let xq0 = gev0.sf_quantile(1e-9).unwrap();
        let xqt = gev_t.sf_quantile(1e-9).unwrap();

        assert!((xq0 - xqt).abs() < 1e-7);
        assert!((gev0.sf(xq0) - 1e-9).abs() <= 1e-15);
        assert!((gev0.mean().unwrap() - EULER_GAMMA).abs() < 1e-15);
        assert!((gev0.variance().unwrap() - PI * PI / 6.0).abs() < 1e-15);

        // Fréchet GEV(10, 2, 0.15) round-trip.
        let gevp = Gev::new(10.0, 2.0, 0.15).unwrap();

        for q in [1e-3, 1e-6, 1e-9] {
            let x = gevp.sf_quantile(q).unwrap();
            assert!((gevp.sf(x) - q).abs() <= 1e-11 * q);
        }
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn pot_pwm_and_mle_recover_gpd_parameters_from_exact_quantiles() {
        let truth = Gpd::new(2.0, 1.5, 0.15).unwrap();
        let n = 400_usize;
        let mut samples = Vec::with_capacity(n + 100);

        // 100 sub-threshold samples + 400 exact stratified GPD exceedances.
        for i in 0..100 {
            samples.push(0.01 * (i as f64));
        }

        for i in 0..n {
            let p = (i as f64 + 0.5) / (n as f64);
            samples.push(truth.quantile(p).unwrap());
        }

        let pwm = fit_pot_pwm(&samples, 2.0).unwrap();
        let mle = fit_pot_mle(&samples, 2.0).unwrap();

        assert_eq!(pwm.exceedances, n);
        assert!((pwm.gpd.scale() - 1.5).abs() < 0.05);
        assert!((pwm.gpd.shape() - 0.15).abs() < 0.03);
        assert!((mle.gpd.scale() - 1.5).abs() < 0.05);
        assert!((mle.gpd.shape() - 0.15).abs() < 0.03);

        let q_true = truth.sf_quantile(1e-6 / 0.8).unwrap();
        let q_mle = mle.tail_quantile(1e-6).unwrap();

        assert!((q_mle - q_true).abs() / q_true < 0.08);
    }
}

//! Publication-grade Wilkinson–Talbot–Heckbert extended nice-tick engine for
//! linear, SI engineering, log-decade, and symmetric-log axes.
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]` and zero
//! UI/rendering dependencies.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use crate::{Arithmetic as _, Elementary as _, Float as _};

/// Errors produced by axis tick layout routines.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum TickError {
    /// A data bound or configuration parameter was NaN or infinite.
    #[error("axis bound or tick parameter is not finite")]
    NonFinite,
    /// Data bounds were reversed (`min > max`).
    #[error("axis bounds are reversed (min > max)")]
    ReversedBounds,
    /// Target tick count was zero or invalid.
    #[error("target tick count must be at least 1")]
    InvalidCount,
    /// Logarithmic axis requires strictly positive bounds (`0 < min <= max`).
    #[error("logarithmic tick generation requires strictly positive bounds")]
    NonPositiveLogBounds,
    /// Symmetric-log linear threshold must be strictly positive and finite.
    #[error("symlog linear threshold must be finite and strictly positive")]
    InvalidThreshold,
}

/// Four-component scoring weights for the Talbot–Lin–Hanrahan (2010) extended
/// Wilkinson tick optimization.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TickWeights {
    /// Preference for simpler step multipliers (`1, 5, 2, 2.5, 4, 3`) and including `0` (default `0.20`).
    pub simplicity: f64,
    /// Preference for tight coverage of `[d_min, d_max]` without excessive padding (default `0.25`).
    pub coverage: f64,
    /// Preference for matching `target_count` ticks closely (default `0.50`).
    pub density: f64,
    /// Preference for legible, compact decimal step values (default `0.05`).
    pub legibility: f64,
}

impl Default for TickWeights {
    fn default() -> Self {
        Self {
            simplicity: 0.20,
            coverage: 0.25,
            density: 0.50,
            legibility: 0.05,
        }
    }
}

/// Configuration for [`extended_wilkinson_ticks`] and [`si_engineering_ticks`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TickConfig {
    /// Desired number of major ticks (default `5`).
    pub target_count: usize,
    /// Require the returned tick range `[axis_min, axis_max]` to enclose `[d_min, d_max]`
    /// (`only_loose`, default `false`).
    pub loose: bool,
    /// Scoring weights for simplicity, coverage, density, and legibility.
    pub weights: TickWeights,
}

impl Default for TickConfig {
    fn default() -> Self {
        Self {
            target_count: 5,
            loose: false,
            weights: TickWeights::default(),
        }
    }
}

impl TickConfig {
    /// Set desired major tick count.
    #[must_use]
    pub const fn with_target_count(mut self, target_count: usize) -> Self {
        self.target_count = target_count;
        self
    }

    /// Require tick bounds to cover the entire data range (`axis_min <= d_min` and `axis_max >= d_max`).
    #[must_use]
    pub const fn with_loose(mut self, loose: bool) -> Self {
        self.loose = loose;
        self
    }

    /// Override scoring weights.
    #[must_use]
    pub const fn with_weights(mut self, weights: TickWeights) -> Self {
        self.weights = weights;
        self
    }

    fn validate(&self) -> Result<(), TickError> {
        if self.target_count == 0 {
            return Err(TickError::InvalidCount);
        }

        let w = self.weights;

        if !w.simplicity.is_finite()
            || !w.coverage.is_finite()
            || !w.density.is_finite()
            || !w.legibility.is_finite()
            || w.simplicity < 0.0
            || w.coverage < 0.0
            || w.density < 0.0
            || w.legibility < 0.0
        {
            return Err(TickError::NonFinite);
        }

        Ok(())
    }
}

/// Major and minor tick layout returned by linear, log, and symlog tick generators.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TickLayout {
    /// Sorted major tick coordinates.
    pub major: Vec<f64>,
    /// Sorted minor tick coordinates (not duplicating major ticks).
    pub minor: Vec<f64>,
    /// Major tick spacing (`0.0` for non-uniform log/symlog axes).
    pub step: f64,
    /// Minimum coordinate spanned by the axis layout.
    pub axis_min: f64,
    /// Maximum coordinate spanned by the axis layout.
    pub axis_max: f64,
    /// Composite Talbot–Wilkinson optimality score (for linear/SI axes; `1.0` for log/symlog).
    pub score: f64,
}

/// SI metric prefix selected for engineering axes (powers of $10^3$ from `10^-24` to `10^24`).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct SiPrefix {
    /// Base-10 exponent (always a multiple of 3 in `-24..=24`).
    pub exponent: i32,
    /// Standard SI symbol (`"f"`, `"p"`, `"n"`, `"µ"`, `"m"`, `""`, `"k"`, `"M"`, `"G"`, etc.).
    pub symbol: &'static str,
    /// Multiplicative scale factor $10^{\text{exponent}}$.
    pub scale: f64,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for SiPrefix {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(serde::Deserialize)]
        struct RawSiPrefix {
            exponent: i32,
            symbol: alloc::string::String,
            scale: f64,
        }

        let raw = RawSiPrefix::deserialize(deserializer)?;

        for &entry in &SI_PREFIXES {
            if entry.exponent == raw.exponent
                && entry.symbol == raw.symbol
                && (entry.scale - raw.scale).abs() <= 1e-12 * entry.scale
            {
                return Ok(entry);
            }
        }

        Err(serde::de::Error::custom(
            "invalid or unrecognized SiPrefix entry",
        ))
    }
}

const SI_PREFIXES: [SiPrefix; 17] = [
    SiPrefix {
        exponent: -24,
        symbol: "y",
        scale: 1e-24,
    },
    SiPrefix {
        exponent: -21,
        symbol: "z",
        scale: 1e-21,
    },
    SiPrefix {
        exponent: -18,
        symbol: "a",
        scale: 1e-18,
    },
    SiPrefix {
        exponent: -15,
        symbol: "f",
        scale: 1e-15,
    },
    SiPrefix {
        exponent: -12,
        symbol: "p",
        scale: 1e-12,
    },
    SiPrefix {
        exponent: -9,
        symbol: "n",
        scale: 1e-9,
    },
    SiPrefix {
        exponent: -6,
        symbol: "µ",
        scale: 1e-6,
    },
    SiPrefix {
        exponent: -3,
        symbol: "m",
        scale: 1e-3,
    },
    SiPrefix {
        exponent: 0,
        symbol: "",
        scale: 1.0,
    },
    SiPrefix {
        exponent: 3,
        symbol: "k",
        scale: 1e3,
    },
    SiPrefix {
        exponent: 6,
        symbol: "M",
        scale: 1e6,
    },
    SiPrefix {
        exponent: 9,
        symbol: "G",
        scale: 1e9,
    },
    SiPrefix {
        exponent: 12,
        symbol: "T",
        scale: 1e12,
    },
    SiPrefix {
        exponent: 15,
        symbol: "P",
        scale: 1e15,
    },
    SiPrefix {
        exponent: 18,
        symbol: "E",
        scale: 1e18,
    },
    SiPrefix {
        exponent: 21,
        symbol: "Z",
        scale: 1e21,
    },
    SiPrefix {
        exponent: 24,
        symbol: "Y",
        scale: 1e24,
    },
];

/// Choose the canonical SI prefix (`10^{3k}`) matching magnitude `value.abs()`.
///
/// For zero, returns the unit prefix (`exponent = 0`, `symbol = ""`, `scale = 1.0`).
#[must_use]
pub fn select_si_prefix(value: f64) -> SiPrefix {
    let mag = value.abs();

    if !mag.is_finite() || mag == 0.0 {
        return SI_PREFIXES[8];
    }

    let exp3 = ((mag.log10().floor() as i32).div_euclid(3) * 3).clamp(-24, 24);
    let idx = ((exp3 + 24) / 3) as usize;
    SI_PREFIXES[idx]
}

/// Engineering axis layout pairing raw SI values with a shared [`SiPrefix`]
/// and pre-scaled tick labels (`scaled_major[i] == layout.major[i] / prefix.scale`).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SiTickLayout {
    /// Underlying raw-unit tick layout.
    pub layout: TickLayout,
    /// Shared SI prefix chosen for axis-scoped display (e.g. `Time (ns)`).
    pub prefix: SiPrefix,
    /// Major ticks divided by `prefix.scale` (cleaned of floating-point noise).
    pub scaled_major: Vec<f64>,
    /// Minor ticks divided by `prefix.scale`.
    pub scaled_minor: Vec<f64>,
}

/// Minor tick density pattern for logarithmic decade axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LogMinorStyle {
    /// No minor ticks.
    None,
    /// Engineering `2, 3, 5` minor ticks per decade (clean uncluttered RF/Bode plots).
    TwoThreeFive,
    /// Full `2, 3, 4, 5, 6, 7, 8, 9` minor ticks per decade.
    FullDecade,
}

#[inline]
fn floor_mod(a: f64, n: f64) -> f64 {
    a - n * (a / n).floor()
}

#[inline]
fn simplicity(q_idx: usize, q_len: usize, j: f64, lmin: f64, lmax: f64, lstep: f64) -> f64 {
    let eps = 1e-10_f64;
    let v = if floor_mod(lmin, lstep) < eps && lmin <= 0.0 && lmax >= 0.0 {
        1.0
    } else {
        0.0
    };

    if q_len <= 1 {
        1.0 - j + v
    } else {
        1.0 - (q_idx as f64) / ((q_len - 1) as f64) - j + v
    }
}

#[inline]
fn simplicity_max(q_idx: usize, q_len: usize, j: f64) -> f64 {
    if q_len <= 1 {
        2.0 - j
    } else {
        1.0 - (q_idx as f64) / ((q_len - 1) as f64) - j + 1.0
    }
}

#[inline]
fn coverage(dmin: f64, dmax: f64, lmin: f64, lmax: f64) -> f64 {
    let range = dmax - dmin;
    let denom = 0.1 * range;
    let a = dmax - lmax;
    let b = dmin - lmin;
    1.0 - f64::midpoint(a * a, b * b) / (denom * denom)
}

#[inline]
fn coverage_max(dmin: f64, dmax: f64, span: f64) -> f64 {
    let range = dmax - dmin;

    if span > range {
        let half = 0.5 * (span - range);
        let denom = 0.1 * range;
        1.0 - (half * half) / (denom * denom)
    } else {
        1.0
    }
}

#[inline]
fn density(k: f64, m: f64, dmin: f64, dmax: f64, lmin: f64, lmax: f64) -> f64 {
    let r = (k - 1.0) / (lmax - lmin);
    let rt = (m - 1.0) / (lmax.max(dmax) - lmin.min(dmin));
    2.0 - (r / rt).max(rt / r)
}

#[inline]
fn density_max(k: f64, m: f64) -> f64 {
    if k >= m {
        2.0 - (k - 1.0) / (m - 1.0)
    } else {
        1.0
    }
}

/// Deterministic legibility score in `[0.5, 1.0]` favoring clean decimal steps
/// (e.g. `1, 2, 5`) over multi-digit fractional steps (e.g. `2.5` or `1.25`).
#[inline]
fn legibility(q: f64, j: f64) -> f64 {
    let frac = (q * j - (q * j).round()).abs();

    if frac < 1e-12 {
        1.0
    } else if (2.0 * q * j - (2.0 * q * j).round()).abs() < 1e-12 {
        0.85
    } else {
        0.65
    }
}

#[inline]
fn clean_tick_value(val: f64, step: f64) -> f64 {
    if val == 0.0 || (step.is_finite() && val.abs() <= 1e-12 * step) {
        0.0
    } else {
        val
    }
}

/// Core Talbot–Lin–Hanrahan (2010) branch-and-bound solver over a rescaled finite
/// interval `[dmin, dmax]` (`dmax > dmin`) using candidate step set `nice_q`.
fn wilkinson_search(
    dmin: f64,
    dmax: f64,
    target_count: usize,
    loose: bool,
    weights: TickWeights,
    nice_q: &[f64],
) -> (f64, f64, f64, f64) {
    let m = (target_count.max(2)) as f64;
    let range = dmax - dmin;

    let mut best_score = -2.0_f64;
    let mut best = (dmin, dmax, range / (m - 1.0));

    let mut j = 1.0_f64;

    while j <= 8.0 {
        for (q_idx, &q) in nice_q.iter().enumerate() {
            let sm = simplicity_max(q_idx, nice_q.len(), j);

            if weights.simplicity * sm + weights.coverage + weights.density + weights.legibility
                < best_score
            {
                break;
            }

            let mut k = 2_usize;

            while k <= (target_count * 4).max(16) {
                let kf = k as f64;
                let dm = density_max(kf, m);

                if weights.simplicity * sm
                    + weights.coverage
                    + weights.density * dm
                    + weights.legibility
                    < best_score
                {
                    break;
                }

                let delta = range / (kf + 1.0) / (j * q);
                let mut z = delta.log10().ceil();

                while z < delta.log10().ceil() + 6.0 {
                    let step = j * q * 10.0_f64.powf(z);

                    if !step.is_finite() || step <= 0.0 {
                        break;
                    }

                    let span = step * (kf - 1.0);
                    let cm = coverage_max(dmin, dmax, span);

                    if weights.simplicity * sm
                        + weights.coverage * cm
                        + weights.density * dm
                        + weights.legibility
                        < best_score
                    {
                        break;
                    }

                    let min_start = ((dmax / step).floor() * j - (kf - 1.0) * j) as i64;
                    let max_start = ((dmin / step).ceil() * j) as i64;

                    if min_start <= max_start && (max_start - min_start) <= 128 {
                        for start in min_start..=max_start {
                            let lmin = (start as f64) * (step / j);
                            let lmax = lmin + span;

                            if loose && (lmin > dmin + 1e-12 * step || lmax < dmax - 1e-12 * step) {
                                continue;
                            }

                            let s = simplicity(q_idx, nice_q.len(), j, lmin, lmax, step);
                            let c = coverage(dmin, dmax, lmin, lmax);
                            let d = density(kf, m, dmin, dmax, lmin, lmax);
                            let l = legibility(q, j);
                            let score = weights.simplicity * s
                                + weights.coverage * c
                                + weights.density * d
                                + weights.legibility * l;

                            if score > best_score {
                                best_score = score;
                                best = (lmin, lmax, step);
                            }
                        }
                    }

                    z += 1.0;
                }

                k += 1;
            }
        }

        j += 1.0;
    }

    (best.0, best.1, best.2, best_score)
}

/// Build clean linear ticks from `[dmin, dmax]` with scale-invariance handling
/// subnormals (`1e-320`) and extreme magnitudes (`1e+300`) without overflow/underflow.
fn linear_ticks_with_q(
    dmin: f64,
    dmax: f64,
    config: TickConfig,
    nice_q: &[f64],
) -> Result<TickLayout, TickError> {
    config.validate()?;

    if !dmin.is_finite() || !dmax.is_finite() {
        return Err(TickError::NonFinite);
    }

    if dmin > dmax {
        return Err(TickError::ReversedBounds);
    }

    if config.target_count == 1 {
        let mid = f64::midpoint(dmin, dmax);
        let tick = if mid == 0.0 { 0.0 } else { mid };
        return Ok(TickLayout {
            major: vec![tick],
            minor: Vec::new(),
            step: 0.0,
            axis_min: tick,
            axis_max: tick,
            score: 1.0,
        });
    }

    // Pad degenerate zero-span intervals symmetrically.
    let (adj_min, adj_max) = if dmin == dmax {
        if dmin == 0.0 {
            (-1.0, 1.0)
        } else {
            let pad = (dmin.abs() * 0.05).max(f64::MIN_POSITIVE * 16.0);
            let lo = (dmin - pad).max(-f64::MAX);
            let hi = (dmax + pad).min(f64::MAX);
            (lo, hi)
        }
    } else {
        (dmin, dmax)
    };

    // Rescale by an exact power of 10 when bounds are extreme or subnormal so
    // `adj_max - adj_min` never overflows or underflows inside the scoring search.
    let max_abs = adj_min.abs().max(adj_max.abs());
    let scale_exp: i32 = if max_abs > 1e100 {
        200
    } else if max_abs > 0.0 && max_abs < 1e-100 {
        -200
    } else {
        0
    };
    let rescale = 10.0_f64.powi(-scale_exp);
    let inv_rescale = 10.0_f64.powi(scale_exp);

    let smin = adj_min * rescale;
    let smax = adj_max * rescale;
    let span_scaled = smax - smin;

    if !span_scaled.is_finite() || span_scaled <= 0.0 {
        return Err(TickError::NonFinite);
    }

    let (lmin_s, lmax_s, step_s, score) = wilkinson_search(
        smin,
        smax,
        config.target_count,
        config.loose,
        config.weights,
        nice_q,
    );

    let count = (((lmax_s - lmin_s) / step_s).round() as usize).clamp(1, 256);
    let raw_step = step_s * inv_rescale;
    let step = if raw_step.is_finite() { raw_step } else { 0.0 };
    let mut major = Vec::with_capacity(count + 1);

    for i in 0..=count {
        let v_s = lmin_s + (i as f64) * step_s;
        let v = clean_tick_value(v_s * inv_rescale, step);

        if v.is_finite() && major.last().is_none_or(|&prev| v > prev) {
            major.push(v);
        }
    }

    if major.is_empty() {
        let lo = if dmin == 0.0 { 0.0 } else { dmin };
        let hi = if dmax == 0.0 { 0.0 } else { dmax };
        major.push(lo);

        if hi > lo {
            major.push(hi);
        }
    }

    // Generate clean minor ticks (4 subdivisions for step leading digit 2/5, 5 for 1).
    let lead_exp = step_s.log10().floor();
    let mantissa = step_s / 10.0_f64.powf(lead_exp);
    let n_sub: usize = if (mantissa - 2.0).abs() < 0.1 || (mantissa - 4.0).abs() < 0.1 {
        4
    } else if (mantissa - 2.5).abs() < 0.1 || (mantissa - 5.0).abs() < 0.1 {
        5
    } else if (mantissa - 3.0).abs() < 0.1 {
        3
    } else {
        5
    };

    let mut minor = Vec::with_capacity(major.len().saturating_sub(1) * (n_sub - 1));

    for w in major.windows(2) {
        let n_sub_f = n_sub as f64;
        let sub_step = (w[1] / n_sub_f) - (w[0] / n_sub_f);

        if !sub_step.is_finite() || sub_step <= 0.0 {
            continue;
        }

        for k in 1..n_sub {
            let mv = clean_tick_value(w[0] + (k as f64) * sub_step, step);

            if mv.is_finite()
                && mv > w[0]
                && mv < w[1]
                && minor.last().is_none_or(|&prev| mv > prev)
            {
                minor.push(mv);
            }
        }
    }

    let axis_min = *major.first().unwrap_or(&dmin);
    let axis_max = *major.last().unwrap_or(&dmax);

    Ok(TickLayout {
        major,
        minor,
        step,
        axis_min,
        axis_max,
        score,
    })
}

/// Compute optimal linear axis ticks via the Talbot–Lin–Hanrahan (2010)
/// extension of Wilkinson's algorithm (`Q = [1, 5, 2, 2.5, 4, 3]`).
///
/// Handles degenerate (`dmin == dmax`), subnormal (`1e-320`), zero-crossing,
/// and astronomical (`1e300`) spans deterministically without `-0.0` artifacts.
///
/// # Errors
///
/// Rejects non-finite bounds, reversed bounds (`dmin > dmax`), or invalid config.
pub fn extended_wilkinson_ticks(
    dmin: f64,
    dmax: f64,
    config: TickConfig,
) -> Result<TickLayout, TickError> {
    const NICE_Q: [f64; 6] = [1.0, 5.0, 2.0, 2.5, 4.0, 3.0];
    linear_ticks_with_q(dmin, dmax, config, &NICE_Q)
}

/// Snap a positive decimal step (e.g. `99.99999999999999` -> `100.0`, `0.20000000000000004` -> `0.2`)
/// to its nearest 4-significant-digit decimal value when within `1e-10` relative tolerance.
fn snap_clean_decimal(val: f64, ref_step: f64) -> f64 {
    if !val.is_finite() || val == 0.0 || (ref_step.is_finite() && val.abs() <= 1e-12 * ref_step) {
        return 0.0;
    }

    if !ref_step.is_finite() || ref_step <= 0.0 {
        return val;
    }

    let exp = ref_step.abs().log10().floor() as i32;
    let dec_unit = 10.0_f64.powi(exp - 2);

    if !dec_unit.is_finite() || dec_unit <= 0.0 {
        return val;
    }

    let snapped = (val / dec_unit).round() * dec_unit;

    if (snapped - val).abs() <= 1e-9 * val.abs().max(ref_step) {
        clean_tick_value(snapped, ref_step)
    } else {
        clean_tick_value(val, ref_step)
    }
}

/// Compute SI engineering axis ticks restricted to crisp `1 / 2 / 5 × 10^k`
/// step sizes and paired with a shared `10^{3m}` [`SiPrefix`] (e.g. `ns`, `µA`, `MHz`).
///
/// # Errors
///
/// Rejects non-finite bounds, reversed bounds, or invalid config.
pub fn si_engineering_ticks(
    dmin: f64,
    dmax: f64,
    config: TickConfig,
) -> Result<SiTickLayout, TickError> {
    const ENG_Q: [f64; 3] = [1.0, 5.0, 2.0];
    let layout = linear_ticks_with_q(dmin, dmax, config, &ENG_Q)?;
    let ref_mag = layout.axis_min.abs().max(layout.axis_max.abs());
    let prefix = select_si_prefix(ref_mag);
    let scaled_step = if layout.step > 0.0 {
        layout.step / prefix.scale
    } else {
        (ref_mag / prefix.scale).max(1.0)
    };

    let scaled_major = layout
        .major
        .iter()
        .map(|&t| snap_clean_decimal(t / prefix.scale, scaled_step))
        .collect();
    let scaled_minor = layout
        .minor
        .iter()
        .map(|&t| snap_clean_decimal(t / prefix.scale, scaled_step))
        .collect();

    Ok(SiTickLayout {
        layout,
        prefix,
        scaled_major,
        scaled_minor,
    })
}

/// Compute logarithmic base-10 axis ticks over strictly positive bounds `[dmin, dmax]`
/// with decade major ticks (strided cleanly across very wide spans) and configurable
/// minor ticks ([`LogMinorStyle::TwoThreeFive`] or [`LogMinorStyle::FullDecade`]).
///
/// For narrow sub-decade spans (`log10(dmax / dmin) < 1.0`), automatically promotes
/// `1, 2, 3, 5 × 10^k` ticks inside `[dmin, dmax]` to majors so short log axes never
/// come back empty.
///
/// # Errors
///
/// Rejects non-finite bounds, non-positive bounds (`dmin <= 0`), reversed bounds,
/// or `target_count == 0`.
pub fn log_decade_ticks(
    dmin: f64,
    dmax: f64,
    target_count: usize,
    minor_style: LogMinorStyle,
) -> Result<TickLayout, TickError> {
    if !dmin.is_finite() || !dmax.is_finite() {
        return Err(TickError::NonFinite);
    }

    if dmin <= 0.0 || dmax <= 0.0 {
        return Err(TickError::NonPositiveLogBounds);
    }

    if dmin > dmax {
        return Err(TickError::ReversedBounds);
    }

    if target_count == 0 {
        return Err(TickError::InvalidCount);
    }

    let log_min = dmin.log10();
    let log_max = dmax.log10();
    let dec_lo = log_min.floor() as i32;
    let dec_hi = log_max.ceil() as i32;

    // Narrow sub-decade or single-point log span: promote 1, 2, 3, 5 * 10^k to majors.
    if (log_max - log_min) < 1.0 {
        let mut major = Vec::new();
        let mut minor = Vec::new();

        for exp in (dec_lo - 1)..=(dec_hi + 1) {
            let base = 10.0_f64.powi(exp);

            if !base.is_finite() || base <= 0.0 {
                continue;
            }

            for mult in [1.0, 2.0, 3.0, 5.0] {
                let v = mult * base;

                if v.is_finite()
                    && v > 0.0
                    && v >= dmin * (1.0 - 1e-12)
                    && v <= dmax * (1.0 + 1e-12)
                    && major.last().is_none_or(|&prev| v > prev)
                {
                    major.push(v);
                }
            }

            if minor_style == LogMinorStyle::FullDecade {
                for mult in [4.0, 6.0, 7.0, 8.0, 9.0] {
                    let v = mult * base;

                    if v.is_finite()
                        && v > 0.0
                        && v >= dmin
                        && v <= dmax
                        && minor.last().is_none_or(|&prev| v > prev)
                    {
                        minor.push(v);
                    }
                }
            }
        }

        if major.is_empty() {
            major.push(dmin);

            if dmax > dmin {
                major.push(dmax);
            }
        }

        let axis_min = *major.first().unwrap_or(&dmin);
        let axis_max = *major.last().unwrap_or(&dmax);

        return Ok(TickLayout {
            major,
            minor,
            step: 0.0,
            axis_min,
            axis_max,
            score: 1.0,
        });
    }

    let total_decades = (dec_hi - dec_lo).max(1) as usize;
    let stride: i32 = if total_decades < target_count {
        1
    } else {
        let raw = (total_decades as f64 / (target_count.max(2) - 1) as f64).ceil() as i32;

        if raw <= 1 {
            1
        } else if raw <= 2 {
            2
        } else if raw <= 3 {
            3
        } else if raw <= 4 {
            4
        } else if raw <= 5 {
            5
        } else if raw <= 6 {
            6
        } else {
            // Round up to a clean multiple of 3 so wide log axes align with SI prefixes.
            ((raw + 2) / 3) * 3
        }
    };

    let start_exp = dec_lo.div_euclid(stride) * stride;
    let mut major = Vec::new();
    let mut exp = start_exp;

    while exp <= dec_hi + stride {
        if exp >= dec_lo && exp <= dec_hi {
            let v = 10.0_f64.powi(exp);

            if v.is_finite() && v > 0.0 && major.last().is_none_or(|&prev| v > prev) {
                major.push(v);
            }
        }

        exp += stride;
    }

    if major.is_empty() {
        let lo = 10.0_f64.powi(dec_lo);
        let hi = 10.0_f64.powi(dec_hi);

        if lo.is_finite() && lo > 0.0 {
            major.push(lo);
        }

        if hi.is_finite() && hi > 0.0 && major.last().is_none_or(|&prev| hi > prev) {
            major.push(hi);
        }

        if major.is_empty() {
            major.push(dmin);

            if dmax > dmin {
                major.push(dmax);
            }
        }
    }

    let mut minor = Vec::new();

    if stride == 1 && minor_style != LogMinorStyle::None {
        let mults: &[f64] = match minor_style {
            LogMinorStyle::None => &[],
            LogMinorStyle::TwoThreeFive => &[2.0, 3.0, 5.0],
            LogMinorStyle::FullDecade => &[2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        };

        for d in dec_lo..dec_hi {
            let base = 10.0_f64.powi(d);

            if !base.is_finite() || base <= 0.0 {
                continue;
            }

            for &m in mults {
                let v = m * base;

                if v.is_finite()
                    && v > 0.0
                    && v >= dmin
                    && v <= dmax
                    && minor.last().is_none_or(|&prev| v > prev)
                {
                    minor.push(v);
                }
            }
        }
    }

    let axis_min = *major.first().unwrap_or(&dmin);
    let axis_max = *major.last().unwrap_or(&dmax);

    Ok(TickLayout {
        major,
        minor,
        step: 0.0,
        axis_min,
        axis_max,
        score: 1.0,
    })
}

/// Compute symmetric-log (`symlog`) axis ticks that transition smoothly between
/// a linear zone `[-linthresh, +linthresh]` around zero and logarithmic decades
/// outside `|x| >= linthresh`.
///
/// Ideal for signed currents, residuals, or transfer sensitivities spanning
/// many orders of magnitude across zero (e.g. `-10 mA .. +10 mA` with `linthresh = 1 nA`).
///
/// # Errors
///
/// Rejects non-finite bounds, reversed bounds, non-positive `linthresh`, or
/// `target_count == 0`.
pub fn symlog_ticks(
    dmin: f64,
    dmax: f64,
    linthresh: f64,
    target_count: usize,
    minor_style: LogMinorStyle,
) -> Result<TickLayout, TickError> {
    if !dmin.is_finite() || !dmax.is_finite() {
        return Err(TickError::NonFinite);
    }

    if dmin > dmax {
        return Err(TickError::ReversedBounds);
    }

    if !linthresh.is_finite() || linthresh <= 0.0 {
        return Err(TickError::InvalidThreshold);
    }

    if target_count == 0 {
        return Err(TickError::InvalidCount);
    }

    // Entire data range falls inside the linear core -> delegate directly to Wilkinson linear.
    if dmin >= -linthresh && dmax <= linthresh {
        return extended_wilkinson_ticks(
            dmin,
            dmax,
            TickConfig::default().with_target_count(target_count),
        );
    }

    let mut major = Vec::new();
    let mut minor = Vec::new();
    let half_target = (target_count / 2).max(2);

    // Negative logarithmic wing: [dmin, -linthresh].
    if dmin < -linthresh {
        let neg = log_decade_ticks(linthresh, -dmin, half_target, minor_style)?;

        for &v in neg.major.iter().rev() {
            major.push(-v);
        }

        for &v in neg.minor.iter().rev() {
            minor.push(-v);
        }
    }

    // Zero tick whenever the range crosses or touches the linear zone.
    if dmin <= 0.0 && dmax >= 0.0 {
        major.push(0.0);
    }

    // Positive logarithmic wing: [linthresh, dmax].
    if dmax > linthresh {
        let pos = log_decade_ticks(linthresh, dmax, half_target, minor_style)?;

        for &v in &pos.major {
            major.push(v);
        }

        for &v in &pos.minor {
            minor.push(v);
        }
    }

    major.sort_by(f64::total_cmp);
    major.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * a.abs().max(b.abs()).max(linthresh));
    minor.sort_by(f64::total_cmp);
    minor.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * a.abs().max(b.abs()).max(linthresh));

    let axis_min = *major.first().unwrap_or(&dmin);
    let axis_max = *major.last().unwrap_or(&dmax);

    Ok(TickLayout {
        major,
        minor,
        step: 0.0,
        axis_min,
        axis_max,
        score: 1.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extended_wilkinson_handles_standard_zero_crossing_degenerate_subnormal_and_huge_ranges() {
        // Standard zero-crossing range should include exact +0.0 and strictly increasing ticks.
        let zero_cross = extended_wilkinson_ticks(-3.7, 4.2, TickConfig::default()).unwrap();
        assert!(zero_cross.major.len() >= 3);
        assert!(zero_cross.major.windows(2).all(|w| w[0] < w[1]));
        assert!(
            zero_cross
                .major
                .iter()
                .any(|&v| v == 0.0 && !v.is_sign_negative())
        );

        // Loose mode must enclose [dmin, dmax].
        let loose = extended_wilkinson_ticks(
            0.13,
            0.87,
            TickConfig::default().with_target_count(5).with_loose(true),
        )
        .unwrap();
        assert!(loose.axis_min <= 0.13 + 1e-12);
        assert!(loose.axis_max >= 0.87 - 1e-12);

        // Tiny span near 1.0.
        let tiny = extended_wilkinson_ticks(1.0, 1.0 + 1e-9, TickConfig::default()).unwrap();
        assert!(tiny.major.len() >= 2);
        assert!(tiny.major.windows(2).all(|w| w[0] < w[1]));

        // Subnormal range (near 1e-315) without underflow!
        let sub = extended_wilkinson_ticks(1e-315, 5e-315, TickConfig::default()).unwrap();
        assert!(sub.major.len() >= 2);
        assert!(sub.major.iter().all(|v| v.is_finite()));
        assert!(sub.major.windows(2).all(|w| w[0] < w[1]));

        // Huge range (near 1e+300) without overflow!
        let huge = extended_wilkinson_ticks(-2e300, 3e300, TickConfig::default()).unwrap();
        assert!(huge.major.len() >= 2);
        assert!(huge.major.iter().all(|v| v.is_finite()));
        assert!(huge.major.windows(2).all(|w| w[0] < w[1]));

        // Degenerate single-point range (zero and non-zero).
        let deg0 = extended_wilkinson_ticks(0.0, 0.0, TickConfig::default()).unwrap();
        assert!(deg0.major.len() >= 2);
        let deg1 = extended_wilkinson_ticks(42.0, 42.0, TickConfig::default()).unwrap();
        assert!(deg1.major.len() >= 2);
    }

    #[test]
    fn si_engineering_log_decade_and_symlog_ticks_are_clean_and_monotonic() {
        // Transient time axis: 0 .. 500 ns -> prefix "n" (1e-9), scaled ticks ~ 0, 100, ..., 500.
        let si = si_engineering_ticks(
            0.0,
            500e-9,
            TickConfig::default().with_target_count(6).with_loose(true),
        )
        .unwrap();
        assert_eq!(si.prefix.symbol, "n");
        assert_eq!(si.prefix.exponent, -9);
        assert!(si.scaled_major.windows(2).all(|w| w[0] < w[1]));
        assert!((si.scaled_major[0] - 0.0).abs() < 1e-12);
        assert!(si.scaled_major.last().copied().unwrap() >= 500.0 - 1e-9);

        // Wide RF frequency log span: 10 Hz .. 10 GHz with 2-3-5 minor ticks.
        let log_rf = log_decade_ticks(10.0, 10e9, 10, LogMinorStyle::TwoThreeFive).unwrap();
        assert_eq!(log_rf.major.len(), 10);
        assert_eq!(log_rf.major[0], 10.0);
        assert!((log_rf.major[9] - 10e9).abs() < 1.0);
        // 9 decades * 3 minor ticks (2, 3, 5) = 27 minor ticks.
        assert_eq!(log_rf.minor.len(), 27);
        assert!(log_rf.minor.windows(2).all(|w| w[0] < w[1]));

        // Narrow sub-decade log span: [1.5, 4.8] promotes nice sub-decade majors.
        let log_narrow = log_decade_ticks(1.5, 4.8, 5, LogMinorStyle::FullDecade).unwrap();
        assert!(log_narrow.major.len() >= 2);
        assert!(log_narrow.major.windows(2).all(|w| w[0] < w[1]));

        // Symmetric log span across zero: -1e-2 .. 1e-2 with linthresh = 1e-6.
        let sym = symlog_ticks(-1e-2, 1e-2, 1e-6, 10, LogMinorStyle::TwoThreeFive).unwrap();
        assert!(sym.major.contains(&0.0));
        assert!(sym.major.windows(2).all(|w| w[0] < w[1]));
        assert!(sym.major.first().copied().unwrap() <= -1e-2 + 1e-12);
        assert!(sym.major.last().copied().unwrap() >= 1e-2 - 1e-12);

        // Very wide 36-decade log span (1e-18 .. 1e18) strides decades cleanly.
        let wide_log = log_decade_ticks(1e-18, 1e18, 8, LogMinorStyle::TwoThreeFive).unwrap();
        assert!(wide_log.major.len() >= 4 && wide_log.major.len() <= 12);
        assert!(wide_log.major.windows(2).all(|w| w[0] < w[1]));

        // Strictly negative linear range and ultra-subnormal span.
        let neg =
            extended_wilkinson_ticks(-12.3, -4.7, TickConfig::default().with_loose(true)).unwrap();
        assert!(neg.axis_min <= -12.3 + 1e-12 && neg.axis_max >= -4.7 - 1e-12);
        assert!(neg.major.windows(2).all(|w| w[0] < w[1]));

        let sub2 = extended_wilkinson_ticks(1e-320, 5e-320, TickConfig::default()).unwrap();
        assert!(sub2.major.len() >= 2 && sub2.major.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn log_decade_ticks_subnormal_and_max_never_emit_zero_or_inf() {
        // Reproduces the stride-skip fallback when `dec_lo = -324` (`10^-324 == 0.0`)
        // or `dec_hi = 309` (`10^309 == +inf`).
        for (dmin, dmax, target) in [
            (f64::from_bits(1), 1e-317, 2),
            (f64::from_bits(1), 5e-323, 2),
            (f64::from_bits(1), f64::MAX, 2),
            (1e301, f64::MAX, 2),
            (1.5e307, f64::MAX, 1),
        ] {
            let layout = log_decade_ticks(dmin, dmax, target, LogMinorStyle::TwoThreeFive).unwrap();
            assert!(!layout.major.is_empty());
            assert!(
                layout.major.iter().all(|&v| v.is_finite() && v > 0.0),
                "non-finite or non-positive major for ({dmin:e}, {dmax:e}, {target}): {:?}",
                layout.major
            );
            assert!(layout.major.windows(2).all(|w| w[0] < w[1]));
            assert!(layout.minor.iter().all(|&v| v.is_finite() && v > 0.0));
        }
    }

    #[test]
    fn ticks_preserve_strict_monotonicity_for_subnormal_narrow_and_extreme_ranges() {
        let cases = [
            // Exact cargo-fuzz reproducer (10-ULP subnormal span with target = 15, loose = true).
            (0.0, f64::from_bits(10), 15, true),
            (0.0, f64::from_bits(1), 15, true),
            (f64::from_bits(1), f64::from_bits(10), 12, false),
            // Narrow normal-scale span (< target_count ULPs wide).
            (1.0, 1.0 + 4.0 * f64::EPSILON, 15, true),
            (1.0, 1.0 + f64::EPSILON, 10, false),
            // Extreme magnitude spans near f64::MAX.
            (-f64::MAX, f64::MAX, 2, true),
            (-f64::MAX, f64::MAX, 8, false),
            (1.0e308, f64::MAX, 5, true),
            (f64::MAX, f64::MAX, 5, true),
        ];

        for (dmin, dmax, target, loose) in cases {
            let cfg = TickConfig::default()
                .with_target_count(target)
                .with_loose(loose);
            let lin = extended_wilkinson_ticks(dmin, dmax, cfg).unwrap();
            assert!(!lin.major.is_empty());
            assert!(lin.major.iter().all(|v| v.is_finite()));
            assert!(
                lin.major.windows(2).all(|w| w[0] < w[1]),
                "non-monotonic major ticks for ({dmin:e}, {dmax:e}, {target}, {loose}): {:?}",
                lin.major
            );
            assert!(lin.minor.iter().all(|v| v.is_finite()));
            assert!(lin.minor.windows(2).all(|w| w[0] < w[1]));

            let si = si_engineering_ticks(dmin, dmax, cfg).unwrap();
            assert_eq!(si.scaled_major.len(), si.layout.major.len());
            assert!(si.scaled_major.iter().all(|v| v.is_finite()));
            assert!(si.scaled_minor.iter().all(|v| v.is_finite()));

            if dmin > 0.0 {
                let log_t =
                    log_decade_ticks(dmin, dmax, target, LogMinorStyle::FullDecade).unwrap();
                assert!(!log_t.major.is_empty());
                assert!(log_t.major.iter().all(|&v| v.is_finite() && v > 0.0));
                assert!(log_t.major.windows(2).all(|w| w[0] < w[1]));
                assert!(log_t.minor.iter().all(|&v| v.is_finite() && v > 0.0));
                assert!(log_t.minor.windows(2).all(|w| w[0] < w[1]));
            }

            let sym =
                symlog_ticks(dmin, dmax, 1.0e-6, target, LogMinorStyle::TwoThreeFive).unwrap();
            assert!(!sym.major.is_empty());
            assert!(sym.major.iter().all(|v| v.is_finite()));
            assert!(sym.major.windows(2).all(|w| w[0] < w[1]));
        }
    }
}

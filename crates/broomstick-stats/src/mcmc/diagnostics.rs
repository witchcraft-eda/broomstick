use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};

use crate::StatsError;

/// Split each chain in half and validate equal lengths (`>= 4` per chain).
fn split_chains<'a>(chains: &'a [&'a [f64]]) -> Result<(Vec<&'a [f64]>, usize), StatsError> {
    if chains.is_empty() {
        return Err(StatsError::InvalidSampleCount);
    }

    let len = chains[0].len();

    if len < 4 {
        return Err(StatsError::InvalidSampleCount);
    }

    let half = len / 2;
    let mut split = Vec::with_capacity(chains.len() * 2);

    for &c in chains {
        if c.len() != len {
            return Err(StatsError::LengthMismatch {
                expected: len,
                actual: c.len(),
            });
        }

        if !c.iter().all(|v| v.is_finite()) {
            return Err(StatsError::InvalidParameter);
        }

        split.push(&c[..half]);
        split.push(&c[len - half..]);
    }

    Ok((split, half))
}

/// Compute Gelman–Rubin–Vehtari split-$\hat{R}$ convergence diagnostic across
/// one or more equal-length scalar chains (`len >= 4`).
///
/// Values near `1.0` (typically `< 1.01`–`1.05`) indicate well-mixed chains.
///
/// # Errors
///
/// Rejects empty chains, chains shorter than `4`, unequal lengths, or non-finite samples.
pub fn split_rhat(chains: &[&[f64]]) -> Result<f64, StatsError> {
    let (split, n) = split_chains(chains)?;
    let m = split.len() as f64;
    let nf = n as f64;

    let mut means = Vec::with_capacity(split.len());
    let mut vars = Vec::with_capacity(split.len());

    for &seg in &split {
        let mean = seg.iter().sum::<f64>() / nf;
        let ss: f64 = seg.iter().map(|&x| (x - mean) * (x - mean)).sum();
        means.push(mean);
        vars.push(ss / (nf - 1.0));
    }

    let grand_mean = means.iter().sum::<f64>() / m;
    let w = vars.iter().sum::<f64>() / m;

    if w <= 0.0 {
        return Ok(1.0);
    }

    let b = (nf / (m - 1.0))
        * means
            .iter()
            .map(|&mu| (mu - grand_mean) * (mu - grand_mean))
            .sum::<f64>();

    let var_plus = ((nf - 1.0) / nf) * w + b / nf;

    Ok((var_plus / w).max(1.0).sqrt())
}

/// Estimate multi-chain effective sample size (ESS) using split-chain pooled
/// variance and Geyer's initial positive sequence truncation.
///
/// # Errors
///
/// Rejects empty chains, chains shorter than `4`, unequal lengths, or non-finite samples.
pub fn effective_sample_size(chains: &[&[f64]]) -> Result<f64, StatsError> {
    let (split, n) = split_chains(chains)?;
    let m_chains = split.len();
    let m = m_chains as f64;
    let nf = n as f64;

    let mut means = Vec::with_capacity(m_chains);
    let mut vars = Vec::with_capacity(m_chains);

    for &seg in &split {
        let mean = seg.iter().sum::<f64>() / nf;
        let ss: f64 = seg.iter().map(|&x| (x - mean) * (x - mean)).sum();
        means.push(mean);
        vars.push(ss / (nf - 1.0));
    }

    let grand_mean = means.iter().sum::<f64>() / m;
    let w = vars.iter().sum::<f64>() / m;

    if w <= 0.0 {
        return Ok(m * nf);
    }

    let b = (nf / (m - 1.0))
        * means
            .iter()
            .map(|&mu| (mu - grand_mean) * (mu - grand_mean))
            .sum::<f64>();

    let var_plus = ((nf - 1.0) / nf) * w + b / nf;
    let max_lag = n.saturating_sub(2);
    let mut rho = Vec::with_capacity(max_lag + 1);
    rho.push(1.0);

    for lag in 1..=max_lag {
        let mut cov_sum = 0.0_f64;

        for (c_idx, &seg) in split.iter().enumerate() {
            let mu = means[c_idx];
            let mut acc = 0.0_f64;

            for i in 0..(n - lag) {
                acc += (seg[i] - mu) * (seg[i + lag] - mu);
            }

            cov_sum += acc / nf;
        }

        let mean_cov = cov_sum / m;
        let rho_k = 1.0 - (w - mean_cov) / var_plus;
        rho.push(rho_k);

        // Stop early once we have an even/odd pair whose sum turns non-positive.
        if lag % 2 == 1 && (rho[lag - 1] + rho[lag]) <= 0.0 {
            break;
        }
    }

    // Geyer's initial monotone positive sequence estimator.
    let mut tau = -1.0_f64;
    let mut prev_pair = f64::INFINITY;
    let mut k = 0_usize;

    while 2 * k + 1 < rho.len() {
        let pair = rho[2 * k] + rho[2 * k + 1];

        if pair <= 0.0 {
            break;
        }

        let monotone_pair = pair.min(prev_pair);
        prev_pair = monotone_pair;
        tau += 2.0 * monotone_pair;
        k += 1;
    }

    let tau = tau.max(1.0 / (m * nf));

    Ok(((m * nf) / tau).min(m * nf))
}
